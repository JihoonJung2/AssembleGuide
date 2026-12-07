"""Replay D01 offline diagnostics into the existing session API (never approve steps).
Run from repository root after the D2 geometry and verify checks.
The API's method='final' denotes the timing method, not final assembly approval.
Every event is pending. No latency is fabricated. Verify labels remain in a local receipt.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/integration/sync_check_1300"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or [int(r["candidate"]) for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"Empty or nonsequential candidates: {path}")
    return rows


def number(row, name):
    raw = row.get(name, "")
    if raw is None or not raw.strip():
        return None
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {name}: {raw}")
    return value


def integer(row, name):
    value = number(row, name)
    if value is None:
        return None
    if value != int(value):
        raise ValueError(f"Expected integer {name}: {value}")
    return int(value)


def prepare(geometry, verify):
    gs, vs = read_rows(geometry), read_rows(verify)
    if len(gs) != 5 or len(vs) != 5:
        raise ValueError("This replay is only for the five D01_P1_01 diagnostic candidates.")
    items = []
    for g, v in zip(gs, vs):
        t = number(v, "time_s")
        gt = number(g, "time_s")
        if t is None or gt is None or t < 0 or abs(t - gt) > 0.04:
            raise ValueError("Geometry and Verify timestamps do not match.")
        step = integer(v, "diagnostic_step")
        if step != int(v["candidate"]) or int(g["reference_candidate"]) != step - 1:
            raise ValueError("Expected one adjacent-reference diagnostic candidate per step.")
        if g["reason"] != v["geometry_reason"]:
            raise ValueError("Geometry and Verify reasons do not match.")
        if g["assembly_verdict"] != "pending" or v["assembly_verdict"] != "pending":
            raise ValueError("Expected diagnostic-only pending rows.")
        geo_ok = g["geometry_ok"].lower() == "true"
        score = number(v, "similarity_score")
        if score is not None and not 0 <= score <= 1:
            raise ValueError("Similarity score outside expected range.")
        rot = integer(v, "observed_orientation") if geo_ok else None
        layer = integer(v, "observed_layer") if geo_ok else None
        if rot not in (None, 0, 90) or (layer is not None and layer < 1):
            raise ValueError("Invalid geometry fields.")
        if layer is not None and layer != integer(g, "layer"):
            raise ValueError("Geometry/Verify layer mismatch.")
        items.append(
            {
                "candidate": step,
                "diagnostic_verify_status": v["verify_status"],
                "geometry_reason": g["reason"],
                "event": {
                    "method": "final",
                    "step": step,
                    "t": t,
                    "state": "judge",
                    "hand_present": False,
                    "pred_block": v.get("observed_block") or None,
                    "pred_score": score,
                    "pred_x_mm": number(g, "corrected_x_mm") if geo_ok else None,
                    "pred_y_mm": number(g, "corrected_y_mm") if geo_ok else None,
                    "pred_rot": rot,
                    "pred_layer": layer,
                    "verdict": "pending",
                    "error_type": None,
                    "latency_s": None,
                },
            }
        )
    return items


def request(base, path, body=None):
    data = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
    req = Request(
        base + path, data=data, headers={"Content-Type": "application/json"} if data else {}
    )
    try:
        with urlopen(req, timeout=10) as response:
            return json.load(response)
    except HTTPError as e:
        raise RuntimeError(
            f'{path}: HTTP {e.code}: {e.read().decode("utf-8", errors="replace")}'
        ) from e
    except (URLError, TimeoutError, OSError) as e:
        raise RuntimeError(f"{path}: {e}") from e


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, default=RUN / "geometry_check/geometry.csv")
    p.add_argument("--verify", type=Path, default=RUN / "verify_check/verify.csv")
    p.add_argument("--api", default=os.environ.get("ASSEMBLEGUIDE_API", "http://127.0.0.1:8000"))
    p.add_argument("--output-dir", type=Path, default=RUN / "server_check")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    items = prepare(a.geometry, a.verify)
    if a.dry_run:
        print(json.dumps(items, indent=2, allow_nan=False))
        return
    base = a.api.rstrip("/")
    if request(base, "/health").get("status") != "ok":
        raise RuntimeError("API health check failed.")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    sid = request(
        base, "/sessions", {"design_id": "D01", "participant": "OFFLINE_D2_D01_P1_01", "mode": "ar"}
    )["session_id"]
    path = "/sessions/" + sid + "/steps"
    receipt_path = a.output_dir / f"{sid}_receipt.json"
    receipt = {
        "session_id": sid,
        "source": "D01_P1_01 offline adjacent candidates",
        "note": "Provisional calibration; similarity is not calibrated confidence; sampled hand-free candidates; no accepted-step advancement or real-time latency. Re-running creates a new diagnostic session.",
        "complete": False,
        "records": [],
    }

    def save():
        receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")

    save()
    print("SESSION:", sid, flush=True)
    print("RECEIPT:", receipt_path, flush=True)
    for item in items:
        event = {"session_id": sid, **item["event"]}
        result = request(base, path, event)
        if result["session_id"] != sid:
            raise RuntimeError("Session ID mismatch in API response.")
        receipt["records"].append({**item, "event": event, "event_id": result["event_id"]})
        save()
        print(
            f"STEP {event['step']}: {event['pred_block']} | diagnostic={item['diagnostic_verify_status']} | saved=pending | event_id={result['event_id']}",
            flush=True,
        )
    saved = request(base, path)
    if len(saved) != len(items):
        raise RuntimeError("Read-back event count mismatch.")
    for actual, rec in zip(saved, receipt["records"]):
        if actual["event_id"] != rec["event_id"] or any(
            actual.get(k) != val for k, val in rec["event"].items()
        ):
            raise RuntimeError("Read-back payload mismatch.")
    receipt["complete"] = True
    save()
    print(f"READBACK OK: {len(saved)}/{len(items)} events; all pending.")
    print("Offline replay only. No verified assembly completion.")


if __name__ == "__main__":
    main()
