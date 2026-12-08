from pathlib import Path
import csv
import cv2
import numpy as np

INPUT_DIR = Path("results/d2_calibration/initial_frames")
OUTPUT_DIR = Path("results/d2_calibration/auto_calibration")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rows = []
failed = []

for path in sorted(INPUT_DIR.glob("*_SIDE.jpg")):

    frame = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if frame is None:
        failed.append(path.stem)
        continue

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        (35, 70, 45),
        (90, 255, 255)
    )

    kernel = np.ones((7, 7), dtype=np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    n, labels, stats, centers = (
        cv2.connectedComponentsWithStats(mask)
    )

    if n <= 1:
        failed.append(path.stem)
        continue

    idx = 1 + np.argmax(stats[1:, 4])

    x, y, w, h, area = [
        int(v) for v in stats[idx]
    ]

    if w < 300 or area < 10000:
        failed.append(path.stem)
        continue

    xs = []
    ys = []

    start_x = x + w // 10
    end_x = x + w * 9 // 10

    for col in range(start_x, end_x):

        pixels = np.flatnonzero(
            labels[:, col] == idx
        )

        if len(pixels) > 0:
            xs.append(col)
            ys.append(int(pixels[-1]))

    if len(xs) < 100:
        failed.append(path.stem)
        continue

    slope, intercept = np.polyfit(xs, ys, 1)

    base_x = 1200
    edge_y = slope * base_x + intercept

    predicted = slope * np.array(xs) + intercept

    rmse = np.sqrt(
        np.mean((np.array(ys) - predicted) ** 2)
    )

    frame_h, frame_w = frame.shape[:2]

    roi_x1 = max(0, x - 30)
    roi_y1 = max(0, y - 180)
    roi_x2 = min(frame_w, x + w + 30)
    roi_y2 = min(frame_h, y + h + 30)

    vis = frame.copy()

    cv2.rectangle(
        vis,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        3
    )

    cv2.rectangle(
        vis,
        (roi_x1, roi_y1),
        (roi_x2, roi_y2),
        (255, 255, 0),
        2
    )

    p1 = (x, int(slope * x + intercept))
    p2 = (x + w, int(slope * (x + w) + intercept))

    cv2.line(vis, p1, p2, (0, 0, 255), 3)

    cv2.putText(
        vis,
        f"Slope: {slope:.4f} RMSE: {rmse:.2f}",
        (x, max(30, roi_y1 - 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    output = OUTPUT_DIR / f"{path.stem}_calib.jpg"

    ok, encoded = cv2.imencode(".jpg", vis)

    if not ok:
        failed.append(path.stem)
        continue

    encoded.tofile(str(output))

    rows.append({
        "session_id": path.stem.replace("_SIDE", ""),
        "base_x": base_x,
        "front_bottom_y": round(float(edge_y), 3),
        "base_y_slope": round(float(slope), 6),
        "fit_rmse_px": round(float(rmse), 3),
        "roi_x1": roi_x1,
        "roi_y1": roi_y1,
        "roi_x2": roi_x2,
        "roi_y2": roi_y2,
        "plate_x": x,
        "plate_y": y,
        "plate_w": w,
        "plate_h": h
    })

    print(
        f"{path.stem}: "
        f"slope={slope:.4f}, "
        f"edge_y={edge_y:.2f}, "
        f"rmse={rmse:.2f}"
    )

if rows:
    csv_path = OUTPUT_DIR / "calibration_candidates.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

print()
print("===== AUTO CALIBRATION RESULT =====")
print("Success:", len(rows))
print("Failed:", failed)
print("Output:", OUTPUT_DIR)
