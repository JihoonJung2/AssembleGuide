from pathlib import Path
import cv2
import numpy as np

from check_d2_layer import VIDEO_DIR, read_frames

path = VIDEO_DIR / "D01_P3_04_SIDE.mp4"
frame = read_frames(path, [0])[0]

hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

mask = cv2.inRange(
    hsv,
    np.array([35, 70, 50]),
    np.array([90, 255, 255]),
)

roi_mask = np.zeros_like(mask)
roi_mask[400:650, 950:1750] = 255

mask = cv2.bitwise_and(mask, roi_mask)

points = []

for x in range(1000, 1700):
    ys = np.where(mask[:, x] > 0)[0]

    if len(ys) >= 10:
        points.append([x, ys.max()])

if len(points) < 30:
    raise RuntimeError("Not enough plate points")

points = np.array(points, dtype=np.float32)

vx, vy, x0, y0 = cv2.fitLine(
    points, cv2.DIST_HUBER, 0, 0.01, 0.01
).flatten()

slope = float(vy / vx)
intercept = float(y0 - slope * x0)

print("===== D01_P3_04 CALIBRATION =====")
print(f"Frame shape: {frame.shape}")
print(f"Points: {len(points)}")
print(f"Slope: {slope:.6f}")
print(f"Intercept: {intercept:.3f}")

preview = frame.copy()

for x, y in points.astype(int):
    cv2.circle(preview, (x, y), 1, (0, 255, 255), -1)

x1 = int(points[:, 0].min())
x2 = int(points[:, 0].max())

y1 = round(slope * x1 + intercept)
y2 = round(slope * x2 + intercept)

cv2.line(
    preview,
    (x1, y1),
    (x2, y2),
    (0, 0, 255),
    3,
)

output = Path("results/d2_calibration")
output.mkdir(parents=True, exist_ok=True)

cv2.imwrite(str(output / "P304_baseline.png"), preview)
cv2.imwrite(str(output / "P304_mask.png"), mask)

print("Images saved:", output)
