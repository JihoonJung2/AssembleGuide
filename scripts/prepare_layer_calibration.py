from pathlib import Path
import csv

INPUT = Path(
    "results/d2_calibration/auto_calibration/"
    "calibration_candidates.csv"
)

OUTPUT = Path(
    "results/d2_calibration/auto_calibration/"
    "layer_calibration.csv"
)

REFERENCE_SESSION = "D01_P1_01"
REFERENCE_BASE_Y = 470.0
PX_PER_MM = 3.4

with INPUT.open("r", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

reference = None

for row in rows:
    if row["session_id"] == REFERENCE_SESSION:
        reference = row
        break

if reference is None:
    raise ValueError("Reference session not found")

reference_edge = float(reference["front_bottom_y"])

results = []

for row in rows:
    edge_y = float(row["front_bottom_y"])
    slope = float(row["base_y_slope"])

    offset_y = edge_y - reference_edge
    base_y = REFERENCE_BASE_Y + offset_y

    result = dict(row)

    result["base_y"] = round(base_y, 3)
    result["px_per_mm"] = PX_PER_MM
    result["offset_y"] = round(offset_y, 3)
    result["reference_session"] = REFERENCE_SESSION
    result["calibration_method"] = "relative_edge_offset"

    results.append(result)

    print(
        f'{row["session_id"]}: '
        f'base_y={base_y:.3f}, '
        f'slope={slope:.6f}, '
        f'offset={offset_y:+.3f}'
    )

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

print()
print("===== LAYER CALIBRATION RESULT =====")
print("Reference:", REFERENCE_SESSION)
print("Sessions:", len(results))
print("Output:", OUTPUT)
