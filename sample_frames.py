import argparse
import math
from pathlib import Path

import cv2


def sample_frames(video_path: Path, output_dir: Path) -> int:
    capture = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        previous_time = -1.0
        previous_second = -1
        saved_count = 0
        while True:
            decoded, frame = capture.read()
            if not decoded:
                break

            time_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            if not math.isfinite(time_ms) or time_ms < 0 or time_ms < previous_time:
                raise ValueError("The video has invalid frame timestamps.")
            previous_time = time_ms
            second = int(time_ms // 1000)
            if second == previous_second:
                continue

            if saved_count == 0:
                output_dir.mkdir(parents=True, exist_ok=False)
            image_path = output_dir / f"frame_{round(time_ms):08d}ms.jpg"
            if not cv2.imwrite(str(image_path), frame):
                raise OSError(f"Could not save frame: {image_path}")
            saved_count += 1
            previous_second = second

        if saved_count == 0:
            raise ValueError("The video contains no readable frames.")
        return saved_count
    finally:
        capture.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save one frame per second of video.")
    parser.add_argument("video", type=Path, help="Path to the input video")
    parser.add_argument("output_dir", type=Path, help="New folder for sampled JPEGs")
    args = parser.parse_args()
    try:
        count = sample_frames(args.video, args.output_dir)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {count} frames to {args.output_dir}")
