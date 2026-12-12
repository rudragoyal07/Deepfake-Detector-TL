import argparse
from pathlib import Path

import cv2
import mediapipe as mp


MODEL_PATH = Path(__file__).parent / "data" / "models" / "blaze_face_full_range.tflite"


def save_frame_faces(frame_path: Path, output_dir: Path, detector) -> int:
    frame = cv2.imread(str(frame_path))
    if frame is None:
        raise ValueError(f"Could not read frame: {frame_path}")

    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    boxes = [detection.bounding_box for detection in detector.detect(image).detections]
    count = 0
    for box in sorted(boxes, key=lambda box: box.origin_x):
        left, top = max(0, box.origin_x), max(0, box.origin_y)
        right = min(width, box.origin_x + box.width)
        bottom = min(height, box.origin_y + box.height)
        if left >= right or top >= bottom:
            continue
        count += 1
        crop_path = output_dir / f"{frame_path.stem}_face_{count:02d}.jpg"
        if not cv2.imwrite(str(crop_path), frame[top:bottom, left:right]):
            raise OSError(f"Could not save face crop: {crop_path}")
    return count


def crop_faces(frames_dir: Path, output_dir: Path) -> int:
    frame_paths = sorted(frames_dir.glob("frame_*ms.jpg"))
    if not frame_paths:
        raise ValueError(f"No sampled frames found in {frames_dir}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Download the MediaPipe model as described in README.md: {MODEL_PATH}")
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH))
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    total_faces = 0
    with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
        for frame_path in frame_paths:
            count = save_frame_faces(frame_path, output_dir, detector)
            print(f"{frame_path.name}: {count} detected")
            total_faces += count

    return total_faces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop faces from sampled frames with MediaPipe.")
    parser.add_argument("frames_dir", type=Path, help="Folder created by sample_frames.py")
    parser.add_argument("output_dir", type=Path, help="New folder for face crops")
    args = parser.parse_args()
    try:
        total = crop_faces(args.frames_dir, args.output_dir)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {total} face crops to {args.output_dir}")
