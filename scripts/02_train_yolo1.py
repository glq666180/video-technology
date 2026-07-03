from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO11m-P2 for road damage detection.")
    parser.add_argument("--data", type=Path, default=Path("data/road_damage.yaml"), help="YOLO dataset yaml.")
    parser.add_argument("--model", default="models/yolo11m-p2.yaml", help="P2 model yaml.")
    parser.add_argument("--pretrained", default="yolo11m.pt", help="Pretrained weights to load after building the YAML model.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=960, help="Image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size. Use 4 if GPU memory is limited.")
    parser.add_argument("--device", default="0", help="CUDA device id, or cpu.")
    parser.add_argument("--workers", type=int, default=4, help="Data loader workers.")
    parser.add_argument("--project", type=Path, default=Path("runs/detect"), help="Ultralytics project directory.")
    parser.add_argument("--name", default="train_all_countries_yolo11m_p2_img960", help="Ultralytics run name.")
    parser.add_argument("--exist-ok", action="store_true", help="Allow overwriting an existing run directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {args.data}")
    if str(args.model).endswith((".yaml", ".yml")) and not Path(args.model).exists():
        raise FileNotFoundError(f"Model yaml not found: {args.model}")

    from ultralytics import YOLO

    model = YOLO(args.model)
    if args.pretrained:
        model.load(args.pretrained)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=args.exist_ok,
    )
    print("Training finished.")
    if hasattr(results, "results_dict"):
        metrics = results.results_dict
        for key in [
            "metrics/precision(B)",
            "metrics/recall(B)",
            "metrics/mAP50(B)",
            "metrics/mAP50-95(B)",
        ]:
            if key in metrics:
                print(f"{key}: {metrics[key]:.4f}")
    print(f"Best weights should be under: {args.project.resolve() / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
