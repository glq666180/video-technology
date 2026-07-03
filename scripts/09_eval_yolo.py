from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from road_damage_utils import CLASS_NAMES, ensure_dir, write_csv


SUMMARY_FIELDS = ["split", "precision", "recall", "mAP50", "mAP50-95"]
PER_CLASS_FIELDS = ["class_id", "class_name", "precision", "recall", "mAP50", "mAP50-95"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLO model and export summary/per-class CSV files.")
    parser.add_argument("--model", type=Path, required=True, help="Trained model weights, usually weights/best.pt.")
    parser.add_argument("--data", type=Path, default=Path("data/road_damage.yaml"), help="YOLO dataset yaml.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Dataset split to evaluate.")
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation image size.")
    parser.add_argument("--batch", type=int, default=8, help="Evaluation batch size.")
    parser.add_argument("--device", default="0", help="CUDA device id, or cpu.")
    parser.add_argument("--project", type=Path, default=Path("runs/detect"), help="Ultralytics output project.")
    parser.add_argument("--name", default="test_eval", help="Ultralytics output run name.")
    parser.add_argument("--out-summary", type=Path, default=Path("outputs/csv/test_eval_summary.csv"))
    parser.add_argument("--out-per-class", type=Path, default=Path("outputs/csv/test_eval_per_class.csv"))
    return parser.parse_args()


def metric_value(metrics: Any, key: str, default: float = 0.0) -> float:
    if hasattr(metrics, "results_dict") and key in metrics.results_dict:
        return float(metrics.results_dict[key])
    return default


def array_item(values: Any, index: int, default: float = 0.0) -> float:
    if values is None:
        return default
    try:
        return float(values[index])
    except (IndexError, TypeError, ValueError):
        return default


def per_class_rows(metrics: Any) -> list[dict[str, object]]:
    box = getattr(metrics, "box", None)
    if box is None:
        return []

    precision = getattr(box, "p", None)
    recall = getattr(box, "r", None)
    map50 = getattr(box, "ap50", None)
    map_all = getattr(box, "ap", None)
    class_indices = getattr(box, "ap_class_index", None)
    if class_indices is None:
        class_indices = list(CLASS_NAMES.keys())

    rows: list[dict[str, object]] = []
    for metric_index, class_id in enumerate(class_indices):
        class_id = int(class_id)
        rows.append(
            {
                "class_id": class_id,
                "class_name": CLASS_NAMES.get(class_id, f"class_{class_id}"),
                "precision": round(array_item(precision, metric_index), 4),
                "recall": round(array_item(recall, metric_index), 4),
                "mAP50": round(array_item(map50, metric_index), 4),
                "mAP50-95": round(array_item(map_all, metric_index), 4),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")
    if not args.data.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {args.data}")

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    metrics = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=True,
    )

    summary_rows = [
        {
            "split": args.split,
            "precision": round(metric_value(metrics, "metrics/precision(B)"), 4),
            "recall": round(metric_value(metrics, "metrics/recall(B)"), 4),
            "mAP50": round(metric_value(metrics, "metrics/mAP50(B)"), 4),
            "mAP50-95": round(metric_value(metrics, "metrics/mAP50-95(B)"), 4),
        }
    ]
    write_csv(args.out_summary, summary_rows, fieldnames=SUMMARY_FIELDS)
    write_csv(args.out_per_class, per_class_rows(metrics), fieldnames=PER_CLASS_FIELDS)

    print("Evaluation finished.")
    print(f"Summary CSV: {args.out_summary}")
    print(f"Per-class CSV: {args.out_per_class}")
    print(
        "Metrics: "
        f"P={summary_rows[0]['precision']}, "
        f"R={summary_rows[0]['recall']}, "
        f"mAP50={summary_rows[0]['mAP50']}, "
        f"mAP50-95={summary_rows[0]['mAP50-95']}"
    )


if __name__ == "__main__":
    main()
