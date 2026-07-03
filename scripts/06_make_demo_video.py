from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a demo road video from an image directory.")
    parser.add_argument("--source", type=Path, default=Path("data/images/test"), help="Source image directory.")
    parser.add_argument("--out", type=Path, default=Path("demo/test_video.mp4"), help="Output video path.")
    parser.add_argument("--fps", type=float, default=8.0, help="Output video FPS.")
    parser.add_argument("--max-frames", type=int, default=120, help="Maximum images to use. Use 0 for all.")
    parser.add_argument("--width", type=int, default=960, help="Output frame width.")
    parser.add_argument("--height", type=int, default=540, help="Output frame height.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.source.exists() or not args.source.is_dir():
        raise FileNotFoundError(f"Image directory not found: {args.source}")

    import cv2

    image_paths = sorted(
        path
        for path in args.source.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    if args.max_frames > 0:
        image_paths = image_paths[: args.max_frames]
    if not image_paths:
        raise RuntimeError(f"No images found in {args.source}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    size = (args.width, args.height)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {args.out}")

    written = 0
    for image_path in image_paths:
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        frame = cv2.resize(frame, size)
        writer.write(frame)
        written += 1
    writer.release()

    print(f"Video created: {args.out}")
    print(f"Frames written: {written}")
    print(f"FPS: {args.fps}")


if __name__ == "__main__":
    main()
