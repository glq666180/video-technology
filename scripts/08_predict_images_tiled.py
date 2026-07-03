from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import numpy as np

from road_damage_utils import CLASS_MAP, CLASS_NAMES, IMAGE_EXTENSIONS, ensure_dir, record_from_box, write_csv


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

COMPARE_FIELDS = [
    "method",
    "images",
    "detected_images",
    "detections",
    "avg_confidence",
    "D00",
    "D10",
    "D20",
    "D40",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run global-local tiled YOLO inference, fuse boxes, and compare with baseline image results."
    )
    parser.add_argument("--model", type=Path, default=Path("runs/detect/train_all_countries/weights/best.pt"))
    parser.add_argument("--source", type=Path, default=Path("data/images/test"))
    parser.add_argument("--out-images", type=Path, default=Path("outputs/images_detected_tiled"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/csv/image_results_tiled.csv"))
    parser.add_argument("--baseline-csv", type=Path, default=Path("outputs/csv/image_results.csv"))
    parser.add_argument("--compare-csv", type=Path, default=Path("outputs/csv/tiled_compare_summary.csv"))
    parser.add_argument("--compare-chart", type=Path, default=Path("outputs/charts/tiled_compare_summary.png"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--tile-size", type=int, default=320)
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--max-images", type=int, default=0, help="0 means all images.")
    return parser.parse_args()


def iter_images(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
        return [source]
    if source.is_dir():
        return sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    raise FileNotFoundError(f"No image file or directory found: {source}")


def unique_output_path(out_dir: Path, image_path: Path, index: int) -> Path:
    ensure_dir(out_dir)
    return out_dir / f"{image_path.stem}_{index:05d}{image_path.suffix.lower()}"


def tile_origins(length: int, tile_size: int, overlap: float) -> list[int]:
    if tile_size <= 0:
        raise ValueError("--tile-size must be positive.")
    if length <= tile_size:
        return [0]
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    origins = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if origins[-1] != last:
        origins.append(last)
    return origins


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    box_area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    boxes_area = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(box_area + boxes_area - inter, 1e-9)


def classwise_nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_threshold: float) -> list[int]:
    keep: list[int] = []
    for class_id in sorted(set(int(v) for v in classes.tolist())):
        idxs = np.where(classes == class_id)[0]
        idxs = idxs[np.argsort(scores[idxs])[::-1]]
        while len(idxs) > 0:
            current = int(idxs[0])
            keep.append(current)
            if len(idxs) == 1:
                break
            remaining = idxs[1:]
            ious = box_iou(boxes[current], boxes[remaining])
            idxs = remaining[ious <= iou_threshold]
    return keep


def predict_array(model, image: np.ndarray, conf: float, imgsz: int, device: str | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    results = model.predict(source=image, conf=conf, imgsz=imgsz, device=device, verbose=False)
    result = results[0]
    if result.boxes is None or len(result.boxes) == 0:
        return (
            np.empty((0, 4), dtype=float),
            np.empty((0,), dtype=float),
            np.empty((0,), dtype=int),
        )
    boxes = result.boxes.xyxy.cpu().numpy().astype(float)
    scores = result.boxes.conf.cpu().numpy().astype(float)
    classes = result.boxes.cls.cpu().numpy().astype(int)
    return boxes, scores, classes


def fused_detections(
    model,
    image: np.ndarray,
    conf: float,
    imgsz: int,
    device: str | None,
    tile_size: int,
    overlap: float,
    nms_iou: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_classes: list[np.ndarray] = []

    boxes, scores, classes = predict_array(model, image, conf=conf, imgsz=imgsz, device=device)
    all_boxes.append(boxes)
    all_scores.append(scores)
    all_classes.append(classes)

    for y0 in tile_origins(height, tile_size, overlap):
        for x0 in tile_origins(width, tile_size, overlap):
            x1 = min(width, x0 + tile_size)
            y1 = min(height, y0 + tile_size)
            tile = image[y0:y1, x0:x1]
            tile_boxes, tile_scores, tile_classes = predict_array(model, tile, conf=conf, imgsz=imgsz, device=device)
            if len(tile_boxes) == 0:
                continue
            tile_boxes[:, [0, 2]] += x0
            tile_boxes[:, [1, 3]] += y0
            tile_boxes[:, [0, 2]] = np.clip(tile_boxes[:, [0, 2]], 0, width)
            tile_boxes[:, [1, 3]] = np.clip(tile_boxes[:, [1, 3]], 0, height)
            all_boxes.append(tile_boxes)
            all_scores.append(tile_scores)
            all_classes.append(tile_classes)

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    classes = np.concatenate(all_classes, axis=0)
    if len(boxes) == 0:
        return boxes, scores, classes
    keep = classwise_nms(boxes, scores, classes, iou_threshold=nms_iou)
    order = np.argsort(scores[keep])[::-1]
    keep = [keep[int(i)] for i in order]
    return boxes[keep], scores[keep], classes[keep]


def draw_detections(image: np.ndarray, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray) -> np.ndarray:
    import cv2

    colors = {
        0: (77, 166, 255),
        1: (80, 200, 120),
        2: (0, 215, 255),
        3: (80, 80, 255),
    }
    annotated = image.copy()
    for box, score, class_id in zip(boxes, scores, classes):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        color = colors.get(int(class_id), (255, 255, 255))
        label = f"{CLASS_NAMES.get(int(class_id), class_id)} {score:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        text_w, text_h = text_size
        text_y = max(0, y1 - text_h - 6)
        cv2.rectangle(annotated, (x1, text_y), (x1 + text_w + 4, text_y + text_h + 6), color, -1)
        cv2.putText(annotated, label, (x1 + 2, text_y + text_h + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return annotated


def summarize_rows(
    method: str,
    rows: Sequence[dict[str, object]],
    images_count: int | None = None,
    allowed_sources: set[str] | None = None,
) -> dict[str, object]:
    class_counts = {code: 0 for code in CLASS_MAP}
    detected_sources = set()
    confidence_sum = 0.0
    filtered_rows = []
    for row in rows:
        source = str(row.get("source", ""))
        if allowed_sources is not None and source not in allowed_sources:
            continue
        filtered_rows.append(row)
        if source:
            detected_sources.add(source)
        code = str(row.get("class_code", ""))
        if code in class_counts:
            class_counts[code] += 1
        try:
            confidence_sum += float(row.get("confidence", 0.0))
        except ValueError:
            pass
    detections = len(filtered_rows)
    return {
        "method": method,
        "images": images_count if images_count is not None else len(detected_sources),
        "detected_images": len(detected_sources),
        "detections": detections,
        "avg_confidence": round(confidence_sum / max(detections, 1), 4),
        **class_counts,
    }


def read_detection_csv(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_compare_chart(rows: Sequence[dict[str, object]], path: Path) -> None:
    if not rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_dir(path.parent)
    labels = [str(row["method"]) for row in rows]
    detections = [int(row["detections"]) for row in rows]
    detected_images = [int(row["detected_images"]) for row in rows]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, detected_images, width, label="Detected images", color="#70AD47")
    ax.bar(x + width / 2, detections, width, label="Detections", color="#4472C4")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    import cv2
    from ultralytics import YOLO

    images = iter_images(args.source)
    if args.max_images > 0:
        images = images[: args.max_images]

    model = YOLO(str(args.model))
    rows: list[dict[str, object]] = []

    for index, image_path in enumerate(images):
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipped unreadable image: {image_path}")
            continue
        height, width = image.shape[:2]
        boxes, scores, classes = fused_detections(
            model=model,
            image=image,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            tile_size=args.tile_size,
            overlap=args.overlap,
            nms_iou=args.nms_iou,
        )
        annotated = draw_detections(image, boxes, scores, classes)
        cv2.imwrite(str(unique_output_path(args.out_images, image_path, index)), annotated)
        for box, score, class_id in zip(boxes, scores, classes):
            record = record_from_box(
                source=image_path.name,
                frame_index=None,
                class_id=int(class_id),
                confidence=float(score),
                xyxy=box,
                image_width=int(width),
                image_height=int(height),
            )
            rows.append(record.as_dict())
        if (index + 1) % 100 == 0:
            print(f"Processed {index + 1}/{len(images)} images, detections={len(rows)}")

    write_csv(args.out_csv, rows, fieldnames=CSV_FIELDS)

    compare_rows = []
    baseline_rows = read_detection_csv(args.baseline_csv)
    selected_sources = {path.name for path in images}
    if baseline_rows:
        compare_rows.append(
            summarize_rows("global_only", baseline_rows, images_count=len(images), allowed_sources=selected_sources)
        )
    compare_rows.append(summarize_rows("global_local_tiled", rows, images_count=len(images)))
    write_csv(args.compare_csv, compare_rows, fieldnames=COMPARE_FIELDS)
    save_compare_chart(compare_rows, args.compare_chart)

    print(f"Processed images: {len(images)}")
    print(f"Detections: {len(rows)}")
    print(f"Annotated images: {args.out_images}")
    print(f"CSV: {args.out_csv}")
    print(f"Compare CSV: {args.compare_csv}")
    print(f"Compare chart: {args.compare_chart}")


if __name__ == "__main__":
    main()
