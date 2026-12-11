from pathlib import Path
from collections import Counter
import csv
import io
import json
import subprocess
from datetime import datetime
from dataclasses import asdict

import cv2
import yaml

from assembleguide.layer.estimate import (
    LayerConfig,
    estimate_layer,
)
from assembleguide.layer.initialize import initialize_side_layer

ROOT = Path(r"C:\AssembleGuide_data\raw\webcam_1211")

gt_text = subprocess.check_output(
    [
        "git", "show",
        "8e6ee2c:docs/evaluation/assembly_gt_1211_final.csv"
    ]
).decode("utf-8-sig")

events = list(csv.DictReader(io.StringIO(gt_text)))

assert len(events) == 47
assert all(
    e["review_status"] == "confirmed"
    for e in events
)

def load_yaml(path):
    return yaml.safe_load(
        Path(path).read_text(encoding="utf-8")
    )

default = load_yaml("configs/default.yaml")
device = load_yaml("configs/device_webcam.yaml")
cal = load_yaml("configs/calibration/webcam_1211.yaml")

settings = dict(default["layer"])
settings.update(device.get("layer", {}))
settings.update(cal.get("layer_overrides", {}))

side = cal["side"]
base_cfg = LayerConfig.from_config(side, settings)
roi = tuple(side["roi"])

sessions = sorted({
    e["session_id"] for e in events
})

assert len(sessions) == 7

videos = {}

for session in sessions:
    matches = list(ROOT.rglob(f"{session}_SIDE.mp4"))

    if len(matches) != 1:
        raise RuntimeError(
            f"{session}: expected one SIDE video, got {matches}"
        )

    videos[session] = matches[0]

def read_frame(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()

    if not ok or frame is None:
        raise RuntimeError(f"Frame read failed: {t}")

    return frame

out = Path("runs/exp3_final") / datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)
out.mkdir(parents=True, exist_ok=False)

protocol = {
    "gt_commit": "8e6ee2c",
    "code_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"]
    ).decode().strip(),
    "scope": "GT-guided SIDE frame-pair evaluation",
    "reference": "hand_in - 0.2 seconds",
    "current": "hand_out + 0.2 seconds",
    "side_offset_s": 0,
    "settings": settings,
    "calibration": cal,
    "events": len(events),
    "videos": {
        k: str(v) for k, v in videos.items()
    },
}

(out / "protocol.json").write_text(
    json.dumps(protocol, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

rows = []
calibrations = {}

for session in sessions:

    print(f"\n=== {session} ===", flush=True)

    cap = cv2.VideoCapture(str(videos[session]))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {session}")

    try:
        session_events = sorted(
            [e for e in events if e["session_id"] == session],
            key=lambda e: float(e["t_hand_in"])
        )

        cfg = None
        calibration_error = ""

        try:
            initial = read_frame(cap, 0.0)

            width, height = side["resolution_wh"]

            if initial.shape[:2] != (height, width):
                raise RuntimeError(
                    f"Unexpected resolution: {initial.shape}"
                )

            cfg, info = initialize_side_layer(
                initial, base_cfg, settings, side
            )

            calibrations[session] = info

        except Exception as exc:
            calibration_error = str(exc)
            calibrations[session] = {
                "status": "failed",
                "reason": calibration_error
            }

        for i, e in enumerate(session_events):

            ref_t = max(0.0, float(e["t_hand_in"]) - 0.2)
            cur_t = float(e["t_hand_out"]) + 0.2

            actual = int(e["actual_layer"])
            predicted = None
            height_mm = None
            reason = calibration_error

            try:
                if cfg is None:
                    reason = "calibration_failed"

                elif i + 1 < len(session_events) and (
                    cur_t >= float(
                        session_events[i + 1]["t_hand_in"]
                    )
                ):
                    reason = "insufficient_hand_free_interval"

                else:
                    ref = read_frame(cap, ref_t)
                    cur = read_frame(cap, cur_t)

                    result = estimate_layer(
                        ref, cur, cfg, roi=roi
                    )

                    predicted = result.layer
                    height_mm = result.height_mm
                    reason = result.reason

            except Exception as exc:
                reason = f"evaluation_error: {exc}"

            if predicted is None:
                status = "UNKNOWN"
            elif predicted == actual:
                status = "CORRECT"
            else:
                status = "WRONG"

            row = {
                "session_id": session,
                "event_id": e["event_id"],
                "design_id": e["design_id"],
                "actual_layer": actual,
                "expected_layer": e["expected_layer"],
                "predicted_layer": predicted,
                "height_mm": height_mm,
                "ref_time": ref_t,
                "cur_time": cur_t,
                "gt_verdict": e["gt_verdict"],
                "reason": reason,
                "status": status,
            }

            rows.append(row)

            print(
                e["event_id"],
                f"GT={actual}",
                f"PRED={predicted}",
                status,
                reason,
                flush=True
            )

    finally:
        cap.release()

def save_csv(path, data):
    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(data[0])
        )
        writer.writeheader()
        writer.writerows(data)

save_csv(out / "event_details.csv", rows)

summary = []

def summarize(group, selected):
    counts = Counter(r["status"] for r in selected)
    n = len(selected)

    return {
        "group": group,
        "total": n,
        "correct": counts["CORRECT"],
        "wrong": counts["WRONG"],
        "unknown": counts["UNKNOWN"],
        "accuracy_pct": round(
            100 * counts["CORRECT"] / n, 2
        ) if n else None,
    }

summary.append(summarize("ALL", rows))

for layer in (1, 2):
    summary.append(summarize(
        f"L{layer}",
        [r for r in rows if r["actual_layer"] == layer]
    ))

for design in ("D01", "D02", "D06"):
    summary.append(summarize(
        design,
        [r for r in rows if r["design_id"] == design]
    ))

for session in sessions:
    summary.append(summarize(
        session,
        [r for r in rows if r["session_id"] == session]
    ))

save_csv(out / "summary.csv", summary)

(out / "calibration.json").write_text(
    json.dumps(calibrations, indent=2, default=str),
    encoding="utf-8"
)

print("\n=== FINAL EXP3 RESULTS ===")

for row in summary:
    print(row)

print("\n=== WRONG LAYER PLACEMENT CASES ===")

for row in rows:
    if row["actual_layer"] != int(row["expected_layer"]):
        print(row)

print("\nSaved:", out.resolve())
print("Evaluated:", len(rows))
print("STEP 146-5 COMPLETE")
