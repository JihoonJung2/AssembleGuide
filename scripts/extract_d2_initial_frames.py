from pathlib import Path
import cv2

VIDEO_DIR = Path(r"C:\AssembleGuide_data\d2_side")
OUTPUT_DIR = Path("results/d2_calibration/initial_frames")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

success = 0
failed = []

for path in sorted(VIDEO_DIR.glob("*.mp4")):
    cap = cv2.VideoCapture(str(path))
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        failed.append(path.name)
        print(path.name, "FAILED")
        continue

    output = OUTPUT_DIR / f"{path.stem}.jpg"

    ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    if ok:
        encoded.tofile(str(output))
        success += 1
        print(path.name, "SAVED")
    else:
        failed.append(path.name)

print()
print("===== FINAL RESULT =====")
print("Success:", success)
print("Failed:", failed)
print("Output:", OUTPUT_DIR)
