from __future__ import annotations

import argparse
from pathlib import Path

from road_damage_utils import IMAGE_EXTENSIONS, record_from_box, write_csv


CSV_FIELDS = [
    "source",
    "frame_index",
    "class_id",
    "class_code",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "image_width",
    "image_height",
    "area_ratio",
    "area_weight",
    "position_weight",
    "risk_score",
    "severity",
    "priority",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO image inference and export risk-aware CSV results.")
    parser.add_argument("--model", type=Path, default=Path("runs/detect/train/weights/best.pt"), help="Trained model path.")
    parser.add_argument("--source", type=Path, default=Path("data/images/test"), help="Image file or directory.")
    parser.add_argument("--out-images", type=Path, default=Path("outputs/images_detected"), help="Annotated image output dir.")
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/csv/image_results.csv"), help="CSV output path.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", default=None, help="CUDA device id, or cpu. Default lets Ultralytics choose.")
    return parser.parse_args()


def iter_images(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
        return [source]
    if source.is_dir():
        return sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    raise FileNotFoundError(f"No image file or directory found: {source}")


def unique_output_path(out_dir: Path, image_path: Path, index: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{image_path.stem}_{index:05d}{image_path.suffix.lower()}"


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    import cv2
    from ultralytics import YOLO

    images = iter_images(args.source)
    model = YOLO(str(args.model))
    rows: list[dict[str, object]] = []

    for index, image_path in enumerate(images):
        results = model.predict(
            source=str(image_path),
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )
        result = results[0]
        height, width = result.orig_shape
        annotated = result.plot()
        cv2.imwrite(str(unique_output_path(args.out_images, image_path, index)), annotated)

        if result.boxes is None:
            continue
        xyxy = result.boxes.xyxy.cpu().numpy()
        cls = result.boxes.cls.cpu().numpy().astype(int)
        conf = result.boxes.conf.cpu().numpy()
        for box, class_id, confidence in zip(xyxy, cls, conf):
            record = record_from_box(
                source=image_path.name,
                frame_index=None,
                class_id=int(class_id),
                confidence=float(confidence),
                xyxy=box,
                image_width=int(width),
                image_height=int(height),
            )
            rows.append(record.as_dict())

    write_csv(args.out_csv, rows, fieldnames=CSV_FIELDS)
    print(f"Processed images: {len(images)}")
    print(f"Detections: {len(rows)}")
    print(f"Annotated images: {args.out_images}")
    print(f"CSV: {args.out_csv}")


if __name__ == "__main__":
    main()
