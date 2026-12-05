"""Collect independent real-world ASL test images for SignBridge AI.

Run from your project folder: python collect_test_images.py
Controls: N = next class, P = previous class, SPACE = save image,
          F = flip preview, Q or ESC = quit.
"""
from pathlib import Path
import cv2

CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["del", "nothing", "space"]
OUTPUT_DIR = Path(__file__).resolve().parent / "real_world_test"
TARGET_PER_CLASS = 20
CAMERA_INDEX = 0
FLIP_CAMERA = True  # Match the default in the project's camera.py
BOX_SIZE = 280


def image_count(folder):
    return sum(1 for p in folder.glob("*.jpg") if p.is_file())


def main():
    global FLIP_CAMERA
    for name in CLASSES:
        (OUTPUT_DIR / name).mkdir(parents=True, exist_ok=True)

    camera = cv2.VideoCapture(CAMERA_INDEX)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not camera.isOpened():
        raise RuntimeError("Cannot open camera. Close other camera apps and retry.")

    selected = 0
    message = "Select class, pose your hand, press SPACE"
    print("Controls: N=next, P=previous, SPACE=save, F=flip, Q/ESC=quit")
    print("Important: use varied positions, backgrounds, and lighting.")
    print(f"Images will be saved to: {OUTPUT_DIR}")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read camera frame")
                break
            if FLIP_CAMERA:
                frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]
            box_size = min(BOX_SIZE, width - 20, height - 110)
            x1 = (width - box_size) // 2
            y1 = max(65, (height - box_size) // 2 - 20)
            x2, y2 = x1 + box_size, y1 + box_size
            roi = frame[y1:y2, x1:x2].copy()  # Save clean ROI, never the UI overlay

            label = CLASSES[selected]
            folder = OUTPUT_DIR / label
            count = image_count(folder)
            total = sum(image_count(OUTPUT_DIR / name) for name in CLASSES)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Class: {label} ({selected+1}/{len(CLASSES)})", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
            cv2.putText(frame, f"Images: {count}/{TARGET_PER_CLASS}  Total: {total}/{TARGET_PER_CLASS*len(CLASSES)}",
                        (12, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(frame, f"Flip: {'ON' if FLIP_CAMERA else 'OFF'}", (12, height - 74),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(frame, "SPACE:Save  N:Next  P:Previous  F:Flip  Q/ESC:Exit",
                        (12, height - 47), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
            cv2.putText(frame, message[:70], (12, height - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            cv2.imshow("SignBridge AI - Real World Data Collection", frame)

            key = cv2.waitKeyEx(30)
            if key in (27, ord('q'), ord('Q')):
                break
            elif key in (ord('n'), ord('N')):
                selected = (selected + 1) % len(CLASSES)
                message = "Selected " + CLASSES[selected]
            elif key in (ord('p'), ord('P')):
                selected = (selected - 1) % len(CLASSES)
                message = "Selected " + CLASSES[selected]
            elif key in (ord('f'), ord('F')):
                FLIP_CAMERA = not FLIP_CAMERA
                message = "Flip " + ("ON" if FLIP_CAMERA else "OFF")
            elif key == 32:
                if roi.size == 0:
                    message = "Empty hand crop - not saved"
                    continue
                if count >= TARGET_PER_CLASS:
                    message = "Target reached; use N for next class"
                    continue
                # Choose next available name: never overwrite previous captures.
                index = 1
                while (folder / f"{label}_{index:03d}.jpg").exists():
                    index += 1
                output_path = folder / f"{label}_{index:03d}.jpg"
                saved = cv2.imwrite(str(output_path), roi, [cv2.IMWRITE_JPEG_QUALITY, 95])
                message = (f"Saved: {label} {count+1}/{TARGET_PER_CLASS}" if saved else "Save failed")
                print(message, output_path if saved else "")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Collection ended. Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
