from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

from road_damage_utils import VIDEO_EXTENSIONS, record_from_box, save_json, write_csv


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
    parser = argparse.ArgumentParser(description="Run YOLO video inference and export annotated video plus CSV.")
    parser.add_argument("--model", type=Path, default=Path("runs/detect/train/weights/best.pt"), help="Trained model path.")
    parser.add_argument("--source", type=Path, required=True, help="Input video path.")
    parser.add_argument("--out-video", type=Path, default=Path("outputs/videos_detected/video_detected.mp4"), help="Output video path.")
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/csv/video_results.csv"), help="CSV output path.")
    parser.add_argument("--summary", type=Path, default=Path("outputs/csv/video_summary.json"), help="Video summary JSON path.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", default=None, help="CUDA device id, or cpu. Default lets Ultralytics choose.")
    parser.add_argument("--smooth-window", type=int, default=5, help="Recent frame window for stable alert.")
    parser.add_argument("--smooth-min", type=int, default=3, help="Minimum detected frames in window for stable alert.")
    return parser.parse_args()


def validate_video(path: Path) -> None:
    if not path.exists() or not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise FileNotFoundError(f"Video file not found or unsupported: {path}")


def draw_risk_labels(frame, records) -> None:
    import cv2

    for record in records:
        label = f"{record.class_code} risk={record.risk_score:.2f} {record.priority}"
        x = max(0, int(record.x1))
        y = max(20, int(record.y1) - 8)
        cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)


def main() -> None:
    args = parse_args()
    validate_video(args.source)
    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    import cv2
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    args.out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {args.out_video}")

    model = YOLO(str(args.model))
    rows: list[dict[str, object]] = []
    recent = deque(maxlen=max(1, args.smooth_window))
    total_frames = 0
    detected_frames = 0
    max_risk = 0.0
    max_risk_frame = -1
    start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(
            source=frame,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )
        result = results[0]
        records = []
        if result.boxes is not None:
            xyxy = result.boxes.xyxy.cpu().numpy()
            cls = result.boxes.cls.cpu().numpy().astype(int)
            conf = result.boxes.conf.cpu().numpy()
            for box, class_id, confidence in zip(xyxy, cls, conf):
                record = record_from_box(
                    source=args.source.name,
                    frame_index=total_frames,
                    class_id=int(class_id),
                    confidence=float(confidence),
                    xyxy=box,
                    image_width=width,
                    image_height=height,
                )
                records.append(record)
                rows.append(record.as_dict())
                if record.risk_score > max_risk:
                    max_risk = record.risk_score
                    max_risk_frame = total_frames

        detected = bool(records)
        recent.append(1 if detected else 0)
        stable_alert = sum(recent) >= args.smooth_min
        if detected:
            detected_frames += 1

        annotated = result.plot()
        draw_risk_labels(annotated, records)
        if stable_alert:
            cv2.putText(annotated, "stable damage alert", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        writer.write(annotated)
        total_frames += 1

    elapsed = max(time.perf_counter() - start, 1e-6)
    cap.release()
    writer.release()

    write_csv(args.out_csv, rows, fieldnames=CSV_FIELDS)
    save_json(
        args.summary,
        {
            "source": str(args.source),
            "output_video": str(args.out_video),
            "total_frames": total_frames,
            "detected_frames": detected_frames,
            "damage_frame_ratio": round(detected_frames / max(total_frames, 1), 4),
            "max_risk": round(max_risk, 4),
            "max_risk_frame": max_risk_frame,
            "avg_fps": round(total_frames / elapsed, 2),
            "smooth_window": args.smooth_window,
            "smooth_min": args.smooth_min,
        },
    )
    print(f"Processed frames: {total_frames}")
    print(f"Detected frames: {detected_frames}")
    print(f"Annotated video: {args.out_video}")
    print(f"CSV: {args.out_csv}")
    print(f"Summary: {args.summary}")


if __name__ == "__main__":
    main()
