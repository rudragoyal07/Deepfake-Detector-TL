import argparse
from pathlib import Path

import cv2
import mediapipe as mp


MODEL_PATH = Path(__file__).parent / "data" / "models" / "blaze_face_full_range.tflite"
DEFAULT_MARGIN = 0.25


def padded_face(
    frame: cv2.typing.MatLike, box: tuple[int, int, int, int], margin: float = DEFAULT_MARGIN
) -> cv2.typing.MatLike | None:
    frame_height, frame_width = frame.shape[:2]
    x, y, width, height = box
    if width <= 0 or height <= 0 or x >= frame_width or y >= frame_height:
        return None
    if x + width <= 0 or y + height <= 0:
        return None
    pad = round(width * margin)
    left = max(0, x - pad)
    top = max(0, y - pad)
    right = min(frame_width, x + width + pad)
    bottom = min(frame_height, y + height + pad)
    return frame[top:bottom, left:right]


def save_frame_faces(frame_path: Path, output_dir: Path, detector, tight_jpeg: bool = False) -> int:
    frame = cv2.imread(str(frame_path))
    if frame is None:
        raise ValueError(f"Could not read frame: {frame_path}")

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    boxes = [detection.bounding_box for detection in detector.detect(image).detections]
    margin = 0 if tight_jpeg else DEFAULT_MARGIN
    extension = ".jpg" if tight_jpeg else ".png"
    count = 0
    for box in sorted(boxes, key=lambda box: box.origin_x):
        bounds = (box.origin_x, box.origin_y, box.width, box.height)
        face = padded_face(frame, bounds, margin)
        if face is None:
            continue
        count += 1
        crop_path = output_dir / f"{frame_path.stem}_face_{count:02d}{extension}"
        if not cv2.imwrite(str(crop_path), face):
            raise OSError(f"Could not save face crop: {crop_path}")
    return count


def crop_faces(frames_dir: Path, output_dir: Path, tight_jpeg: bool = False) -> int:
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
            count = save_frame_faces(frame_path, output_dir, detector, tight_jpeg)
            print(f"{frame_path.name}: {count} detected")
            total_faces += count

    return total_faces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop faces from sampled frames with MediaPipe.")
    parser.add_argument("frames_dir", type=Path, help="Folder created by sample_frames.py")
    parser.add_argument("output_dir", type=Path, help="New folder for face crops")
    parser.add_argument("--tight-jpeg", action="store_true", help="Save the original Week 1 tight JPEG crops")
    args = parser.parse_args()
    try:
        total = crop_faces(args.frames_dir, args.output_dir, args.tight_jpeg)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {total} face crops to {args.output_dir}")
