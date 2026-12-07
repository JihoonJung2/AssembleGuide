"""One-command D01_P1_01 offline integration diagnostic, not a live judge.
Uses existing member D integration scripts; never approves a placement.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = (
    "app_integration.py",
    "preview_d2_frames.py",
    "check_top_recognition.py",
    "check_d2_geometry.py",
    "check_d2_verify.py",
    "check_d2_ar.py",
    "replay_d2_to_server.py",
)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run_step(script, *args):
    print("\n>>>", script, *map(str, args), flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    subprocess.run(
        [sys.executable, "-u", str(ROOT / script), *map(str, args)], cwd=ROOT, env=env, check=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--top", default=os.getenv("TOP"), required=not bool(os.getenv("TOP")))
    p.add_argument("--side", default=os.getenv("SIDE"), required=not bool(os.getenv("SIDE")))
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    p.add_argument("--data-dir", type=Path, default=ROOT.parent / "AssembleGuide/data/d1")
    p.add_argument("--calibration", type=Path, default=ROOT / "configs/calibration/d2.yaml")
    p.add_argument(
        "--side-offset",
        type=float,
        required=True,
        help="Provisional local SIDE time shift in seconds",
    )
    p.add_argument(
        "--plate-surface-z-mm", type=float, required=True, help="Explicit provisional plate height"
    )
    p.add_argument(
        "--reuse-candidates",
        type=Path,
        help="Optional previously generated candidates.csv for these same videos; do not rerun B timing",
    )
    p.add_argument(
        "--upload",
        action="store_true",
        help="Create a new diagnostic session on the API; all events pending",
    )
    p.add_argument("--api", default=os.getenv("ASSEMBLEGUIDE_API", "http://127.0.0.1:8001"))
    a = p.parse_args()
    if not all(math.isfinite(x) for x in (a.side_offset, a.plate_surface_z_mm)):
        p.error("Offset and plate height must be finite")
    top, side = Path(a.top).resolve(), Path(a.side).resolve()
    out, data, cal = a.output.resolve(), a.data_dir.resolve(), a.calibration.resolve()
    if top.stem != "D01_P1_01_TOP" or side.stem != "D01_P1_01_SIDE":
        p.error("This diagnostic is only for the D01_P1_01 pair (not arbitrary D2 recordings)")
    for f in (top, side, cal, *(ROOT / s for s in SCRIPTS)):
        if not f.is_file():
            p.error(f"Missing file: {f}")
    if not data.is_dir():
        p.error(f"Missing D1 support directory: {data}")
    if out.exists():
        p.error(f"Choose a new output folder: {out}")
    reused = a.reuse_candidates.resolve() if a.reuse_candidates else None
    if reused and not reused.is_file():
        p.error(f"Missing candidate CSV: {reused}")
    if a.upload:
        from replay_d2_to_server import request

        if request(a.api.rstrip("/"), "/health").get("status") != "ok":
            p.error("API health check failed")
    # The B candidate generator requires that its output directory does not exist.
    out.mkdir(parents=True)
    manifest = {
        "mode": "offline_diagnostic",
        "video_pair": "D01_P1_01",
        "top": top.name,
        "side": side.name,
        "side_offset_s": a.side_offset,
        "plate_surface_z_mm": a.plate_surface_z_mm,
        "calibration": str(cal),
        "reuse_candidates": str(reused) if reused else None,
        "started_utc": datetime.now(UTC).isoformat(),
        "status": "running",
        "completed_stages": [],
        "limitations": [
            "adjacent candidate references, not accepted-step references",
            "one candidate per design step; no real-time state progression",
            "provisional calibration and video alignment",
            "single-frame similarity proxy; area filter not exercised",
            "no verified assembly completion or real-time latency",
        ],
    }
    report = out / "integration_summary.json"

    def save():
        report.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )

    def done(stage):
        manifest["completed_stages"].append(stage)
        save()

    save()
    # Keep all outputs together, while allowing B to create a fresh child directory.
    run = out / "diagnostic"
    try:
        if reused:
            run.mkdir()
            shutil.copy2(reused, run / "candidates.csv")
            done("candidates_reused")
        else:
            run_step(
                "app_integration.py", "candidates", "--top", top, "--design", "D01", "--output", run
            )
            done("candidates_generated")
        candidates = run / "candidates.csv"
        if len(rows(candidates)) != 5:
            raise ValueError(
                "D01 diagnostic requires 5 candidates; stop rather than assume step mapping"
            )
        run_step(
            "preview_d2_frames.py",
            "--top",
            top,
            "--side",
            side,
            "--side-offset",
            a.side_offset,
            "--candidates",
            candidates,
        )
        for i in range(6):
            for view in ("TOP", "SIDE"):
                if not (run / "frame_preview" / f"{i:02d}_{view}.jpg").is_file():
                    raise RuntimeError(f"Missing frame {i:02d}_{view}")
        done("paired_frame_extraction")
        run_step("check_top_recognition.py", "--data-dir", data, "--run-dir", run)
        rec = run / "top_recognition/predictions.csv"
        done("recognition")
        run_step(
            "check_d2_geometry.py",
            "--calibration",
            cal,
            "--run-dir",
            run,
            "--plate-surface-z-mm",
            a.plate_surface_z_mm,
        )
        geo = run / "geometry_check/geometry.csv"
        done("geometry")
        ver = run / "verify_check/verify.csv"
        run_step("check_d2_verify.py", "--geometry", geo, "--recognition", rec, "--output", ver)
        vs = rows(ver)
        if len(vs) != 5 or any(r["assembly_verdict"] != "pending" for r in vs):
            raise RuntimeError("Unexpected diagnostic verdicts; stop before API")
        manifest["verify_counts"] = {
            s: sum(r["verify_status"] == s for r in vs)
            for s in sorted({r["verify_status"] for r in vs})
        }
        manifest["geometry_ok"] = sum(r["geometry_ok"].lower() == "true" for r in rows(geo))
        done("verify")
        for mode in ("2d", "3d"):
            run_step(
                "check_d2_ar.py",
                "--run-dir",
                run,
                "--calibration",
                cal,
                "--mode",
                mode,
                "--plate-surface-z-mm",
                a.plate_surface_z_mm,
            )
            done("ar_" + mode)
        args = [
            "--geometry",
            geo,
            "--verify",
            ver,
            "--api",
            a.api,
            "--output-dir",
            run / "server_check",
        ]
        if a.upload:
            run_step("replay_d2_to_server.py", *args)
            receipts = list((run / "server_check").glob("*_receipt.json"))
            if len(receipts) != 1:
                raise RuntimeError("Expected one API receipt")
            receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
            if not receipt.get("complete") or len(receipt.get("records", [])) != 5:
                raise RuntimeError("API receipt incomplete")
            manifest["session_id"] = receipt["session_id"]
            done("api_upload_and_readback")
        else:
            run_step("replay_d2_to_server.py", *args, "--dry-run")
            done("api_payload_dry_run")
        manifest["status"] = "diagnostic_complete"
        save()
    except (Exception, KeyboardInterrupt) as e:
        manifest["status"] = "stopped"
        manifest["error"] = str(e)
        save()
        raise
    print("\nDIAGNOSTIC COMPLETE:", manifest["verify_counts"], "| assembly all pending", flush=True)
    print("SUMMARY:", report, flush=True)


if __name__ == "__main__":
    main()
