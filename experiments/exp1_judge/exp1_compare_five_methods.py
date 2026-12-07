#!/usr/bin/env python3
"""AssembleGuide B / Exp1: offline request-TIMING comparison for five methods.

This does NOT score brick classification or correct assembly. Data splits supplied by
manifest are considered DEVELOPMENT if manually tuned on; do not publish as test.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

from evaluate_verify_timing import evaluate

METHODS = ("single", "hand_mask", "fixed_wait", "settle", "final")


def read_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_frames(hand_path: Path, motion_path: Path):
    hs, ms = read_rows(hand_path), read_rows(motion_path)
    if not hs or len(hs) != len(ms):
        raise ValueError(f"손/움직임 프레임 수 불일치: {hand_path}: {len(hs)} vs {len(ms)}")
    frames = []
    prev_frame, prev_ms = -1, -1
    for h, m in zip(hs, ms):
        idx = int(h["frame"])
        t = int(h["timestamp_ms"])
        if idx != int(m["frame"]) or idx != prev_frame + 1 or t <= prev_ms:
            raise ValueError(f"프레임 또는 시각 불일치: {hand_path}: {idx} @ {t}")
        if abs(t - int(m["timestamp_ms"])) > 40:
            raise ValueError(f"hand/motion timestamp 차이가 40ms 초과: frame {idx}")
        raw = int(h["hand_detected"])
        move = int(m["motion_active"])
        if raw not in (0, 1) or move not in (0, 1):
            raise ValueError("hand_detected / motion_active must be 0 or 1")
        frames.append({"frame": idx, "ms": t, "hand": bool(raw), "motion": bool(move)})
        prev_frame, prev_ms = idx, t
    return frames


def request(frame, why):
    return {"frame": frame["frame"], "time_s": round(frame["ms"] / 1000, 3), "origin": why}


def single(frames):
    """Single-frame motion falling edge; NO confirmation, hand gate or cooldown."""
    result = []
    prev_motion = False
    for f in frames:
        if prev_motion and not f["motion"]:
            result.append(request(f, "motion_fall"))
        prev_motion = f["motion"]
    return result


def hand_mask(frames):
    """Signal-level hand gating only (NOT an actual pixel/segmentation hand mask).

    A work candidate begins when raw hand OR motion is present. First inactive
    frame produces a request. This is intentionally without temporal smoothing.
    """
    result = []
    active = False
    for f in frames:
        now = f["hand"] or f["motion"]
        if active and not now:
            result.append(request(f, "no_hand_no_motion"))
        active = now
    return result


def fixed_wait(frames, wait_ms=700):
    """Raw hand seen -> WAIT fixed ms from last raw hand detection -> one request.

    No motion input; a hand completely missed by detector cannot trigger this.
    """
    result = []
    last_hand = None
    armed = False
    for f in frames:
        if f["hand"]:
            last_hand, armed = f["ms"], True
        elif armed and last_hand is not None and f["ms"] - last_hand >= wait_ms:
            result.append(request(f, "raw_hand_fixed_wait"))
            armed = False
    return result


def settle(frames, stable_frames=10, motion_confirm_frames=3, cooldown_frames=5):
    """Initial prototype's state machine: raw hand OR motion + N stable frames.

    No temporal hand hold, no HSV change gate, no deferred cooldown candidate.
    """
    if min(stable_frames, motion_confirm_frames, cooldown_frames) < 1:
        raise ValueError("frame parameters must be >= 1")
    state = "READY"
    stable = cooldown_still = moving_streak = 0
    result = []
    for f in frames:
        moving_streak = moving_streak + 1 if f["motion"] else 0
        active = f["hand"] or f["motion"]
        if state == "READY":
            if f["hand"] or moving_streak >= motion_confirm_frames:
                state, stable = "WORK_ACTIVE", 0
        elif state == "WORK_ACTIVE":
            if not active:
                state, stable = "STABILIZING", 1
        elif state == "STABILIZING":
            if active:
                state, stable = "WORK_ACTIVE", 0
            else:
                stable += 1
                if stable >= stable_frames:
                    result.append(request(f, "settle_stable"))
                    state, cooldown_still = "COOLDOWN", 0
        elif state == "COOLDOWN":
            cooldown_still = cooldown_still + 1 if not active else 0
            if cooldown_still >= cooldown_frames:
                state, moving_streak = "READY", 0
        else:
            raise RuntimeError(state)
    return result


def read_final_events(path: Path):
    rows = read_rows(path)
    if rows and "time_s" not in rows[0]:
        raise ValueError(f"final 요청에 time_s 없음: {path}")
    events = []
    prev_t = -1.0
    for r in rows:
        t = float(r["time_s"])
        if t < 0 or t <= prev_t:
            raise ValueError("final 요청이 음수·중복·비단조 시간임")
        prev_t = t
        events.append(
            {
                "frame": int(r["frame"]) if r.get("frame") else "",
                "time_s": round(t, 3),
                "origin": r.get("origin", "v3"),
                "change_ratio": r.get("change_ratio", ""),
                "from_cooldown": r.get("from_cooldown", ""),
            }
        )
    return events


def resolve(root: Path, location: str):
    p = Path(location).expanduser()
    return p if p.is_absolute() else root / p


def metrics(summary):
    match = summary["matched_steps"]
    placed = summary["placement_steps"]
    calls = summary["request_count"]
    precision = match / calls if calls else 0.0
    recall = match / placed if placed else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "request_precision": round(precision, 4),
        "step_recall": round(recall, 4),
        "request_f1": round(f1, 4),
    }


def run(
    manifest_path: Path,
    project_root: Path,
    output_dir: Path,
    wait_ms: int,
    stable_frames: int,
    motion_confirm_frames: int,
    cooldown_frames: int,
):
    if wait_ms < 0:
        raise ValueError("wait-ms must be non-negative")
    manifest = read_rows(manifest_path)
    if not manifest:
        raise ValueError("manifest is empty")
    required = {"session", "hand_csv", "motion_csv", "gt_csv", "final_requests_csv"}
    if not required.issubset(manifest[0]):
        raise ValueError(f"manifest needs {sorted(required)}")
    if len(set(r["session"] for r in manifest)) != len(manifest):
        raise ValueError("duplicate session names in manifest")

    all_summary = []
    latency_lists = {method: [] for method in METHODS}
    for item in manifest:
        name = item["session"]
        if not name or "/" in name or "\\" in name or ".." in name:
            raise ValueError(f"Invalid session: {name!r}")
        paths = {key: resolve(project_root, item[key]) for key in required if key != "session"}
        for key, p in paths.items():
            if not p.is_file():
                raise FileNotFoundError(f"{name}: {key} 파일 없음: {p}")
        frames = load_frames(paths["hand_csv"], paths["motion_csv"])
        final_events = read_final_events(paths["final_requests_csv"])
        for e in final_events:
            if not isinstance(e["frame"], int) or not 0 <= e["frame"] < len(frames):
                raise ValueError(f'{name}: final VERIFY 요청 프레임 인덱스 이상: {e["frame"]}')
            frame_s = frames[e["frame"]]["ms"] / 1000
            if abs(e["time_s"] - frame_s) > 0.05:
                raise ValueError(
                    f"{name}: final 요청 시간과 hand/motion CSV 프레임이 맞지 않음: "
                    f'{e["time_s"]} vs {frame_s:.3f}'
                )
        method_events = {
            "single": single(frames),
            "hand_mask": hand_mask(frames),
            "fixed_wait": fixed_wait(frames, wait_ms=wait_ms),
            "settle": settle(
                frames,
                stable_frames=stable_frames,
                motion_confirm_frames=motion_confirm_frames,
                cooldown_frames=cooldown_frames,
            ),
            "final": final_events,
        }
        for method, events in method_events.items():
            folder = output_dir / "sessions" / name / method
            outfile = folder / "verify_requests.csv"
            fields = ["frame", "time_s", "origin", "change_ratio", "from_cooldown"]
            write_rows(outfile, events, fields)
            summary, step_rows, audit = evaluate(paths["gt_csv"], outfile)
            if summary["session"] != name:
                raise ValueError(
                    f'manifest session vs GT name mismatch: {name}, {summary["session"]}'
                )
            write_rows(folder / "step_alignment.csv", step_rows, list(step_rows[0]))
            write_rows(
                folder / "request_audit.csv", audit, ["time_s", "step", "status", "latency_s"]
            )
            row = {
                "split": item.get("split", "development"),
                "session": name,
                "method": method,
                **summary,
                **metrics(summary),
            }
            all_summary.append(row)
            latency_lists[method].extend(
                float(e["latency_s"]) for e in audit if e["status"] == "MATCHED"
            )
            print(
                f'{name:<18} {method:<11} requests={summary["request_count"]:>3} '
                f'matched={summary["matched_steps"]}/{summary["placement_steps"]} '
                f'early={summary["early_events"]} '
                f'dup={summary["duplicate_events"]} extra={summary["other_extra_events"]}'
            )

    write_rows(output_dir / "session_method_summary.csv", all_summary, list(all_summary[0]))
    aggregated = []
    for method in METHODS:
        rows = [r for r in all_summary if r["method"] == method]
        sums = {
            k: sum(int(r[k]) for r in rows)
            for k in (
                "placement_steps",
                "matched_steps",
                "missing_steps",
                "request_count",
                "early_events",
                "duplicate_events",
                "other_extra_events",
            )
        }
        row = {
            "method": method,
            "sessions": len(rows),
            **sums,
            "matched_delay_mean_s": (
                round(mean(latency_lists[method]), 3) if latency_lists[method] else ""
            ),
            **metrics(sums),
        }
        aggregated.append(row)
    write_rows(output_dir / "aggregate_by_method.csv", aggregated, list(aggregated[0]))
    print("\n=== Aggregate: DEVELOPMENT timing evaluation, not assembly accuracy ===")
    for x in aggregated:
        print(
            f'{x["method"]:<11} matched={x["matched_steps"]}/{x["placement_steps"]} '
            f'requests={x["request_count"]} early={x["early_events"]} '
            f'dup={x["duplicate_events"]} extra={x["other_extra_events"]} '
            f'latency={x["matched_delay_mean_s"]}s'
        )
    print(f"저장 위치: {output_dir}")
    print(
        "경고: 실험 1 예비 비교. 조립 정오 Accuracy 아님. hand_mask는 픽셀 마스킹이 아닌 신호 gating 대리 방식."
    )
    return aggregated


def main():
    p = argparse.ArgumentParser(
        description="B 파트 실험 1: 다섯 방법 VERIFY_REQUEST 시점 예비 비교"
    )
    p.add_argument("--manifest", type=Path, default=Path("examples/exp1_manifest_dev.csv"))
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--output", type=Path, default=Path("results/exp1/five_methods_dev"))
    p.add_argument("--wait-ms", type=int, default=700)
    p.add_argument("--stable-frames", type=int, default=10)
    p.add_argument("--motion-confirm-frames", type=int, default=3)
    p.add_argument("--cooldown-frames", type=int, default=5)
    args = p.parse_args()
    run(
        args.manifest,
        args.project_root,
        args.output,
        args.wait_ms,
        args.stable_frames,
        args.motion_confirm_frames,
        args.cooldown_frames,
    )


if __name__ == "__main__":
    main()
