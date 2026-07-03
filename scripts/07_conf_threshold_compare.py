from __future__ import annotations

import argparse
from pathlib import Path

from road_damage_utils import CLASS_MAP, IMAGE_EXTENSIONS, ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare detection counts under different confidence thresholds.")
    parser.add_argument("--model", type=Path, default=Path("runs/detect/train_all_countries/weights/best.pt"))
    parser.add_argument("--source", type=Path, default=Path("data/images/test"))
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.20, 0.25, 0.40, 0.50])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/csv/conf_threshold_comparison.csv"))
    parser.add_argument("--out-chart", type=Path, default=Path("outputs/charts/conf_threshold_comparison.png"))
    return parser.parse_args()


def iter_images(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
        return [source]
    if source.is_dir():
        return sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    raise FileNotFoundError(f"No image file or directory found: {source}")


def class_code_from_id(class_id: int) -> str:
    for code, idx in CLASS_MAP.items():
        if idx == class_id:
            return code
    return f"class_{class_id}"


def save_chart(df, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_dir(path.parent)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(df["confidence_threshold"], df["detections"], marker="o", label="Detections", color="#4472C4")
    ax1.plot(df["confidence_threshold"], df["detected_images"], marker="s", label="Detected images", color="#70AD47")
    ax1.set_xlabel("Confidence threshold")
    ax1.set_ylabel("Count")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    import pandas as pd
    from ultralytics import YOLO

    images = iter_images(args.source)
    model = YOLO(str(args.model))
    rows = []

    for threshold in args.thresholds:
        detections = 0
        detected_images = 0
        class_counts = {code: 0 for code in CLASS_MAP}
        confidence_sum = 0.0

        for image_path in images:
            results = model.predict(
                source=str(image_path),
                conf=threshold,
                imgsz=args.imgsz,
                device=args.device,
                verbose=False,
            )
            result = results[0]
            if result.boxes is None or len(result.boxes) == 0:
                continue
            detected_images += 1
            cls = result.boxes.cls.cpu().numpy().astype(int)
            conf = result.boxes.conf.cpu().numpy()
            detections += len(cls)
            confidence_sum += float(conf.sum())
            for class_id in cls:
                class_counts[class_code_from_id(int(class_id))] += 1

        rows.append(
            {
                "confidence_threshold": threshold,
                "images": len(images),
                "detected_images": detected_images,
                "detections": detections,
                "avg_confidence": round(confidence_sum / max(detections, 1), 4),
                **class_counts,
            }
        )

    df = pd.DataFrame(rows)
    ensure_dir(args.out_csv.parent)
    df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    save_chart(df, args.out_chart)
    print(df.to_string(index=False))
    print(f"CSV: {args.out_csv}")
    print(f"Chart: {args.out_chart}")


if __name__ == "__main__":
    main()
