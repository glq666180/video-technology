from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


CLASS_MAP = {
    "D00": 0,
    "D10": 1,
    "D20": 2,
    "D40": 3,
}

CLASS_NAMES = {
    0: "D00_longitudinal_crack",
    1: "D10_transverse_crack",
    2: "D20_alligator_crack",
    3: "D40_pothole",
}

CLASS_DISPLAY = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole",
}

CLASS_RISK_WEIGHT = {
    "D00": 0.55,
    "D10": 0.60,
    "D20": 0.80,
    "D40": 1.00,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


@dataclass(frozen=True)
class DetectionRecord:
    source: str
    frame_index: int | None
    class_id: int
    class_code: str
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    image_width: int
    image_height: int
    area_ratio: float
    area_weight: float
    position_weight: float
    risk_score: float
    severity: str
    priority: str

    def as_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "frame_index": "" if self.frame_index is None else self.frame_index,
            "class_id": self.class_id,
            "class_code": self.class_code,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
            "x2": round(self.x2, 2),
            "y2": round(self.y2, 2),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "area_ratio": round(self.area_ratio, 6),
            "area_weight": round(self.area_weight, 3),
            "position_weight": round(self.position_weight, 3),
            "risk_score": round(self.risk_score, 4),
            "severity": self.severity,
            "priority": self.priority,
        }


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def class_code_from_id(class_id: int) -> str:
    for code, idx in CLASS_MAP.items():
        if idx == class_id:
            return code
    return f"class_{class_id}"


def class_name_from_id(class_id: int) -> str:
    return CLASS_NAMES.get(class_id, f"class_{class_id}")


def area_weight(area_ratio: float) -> float:
    if area_ratio < 0.005:
        return 0.30
    if area_ratio <= 0.02:
        return 0.60
    return 1.00


def position_weight(x_center: float, y_center: float, width: int, height: int) -> float:
    x_norm = x_center / max(width, 1)
    y_norm = y_center / max(height, 1)
    in_center_x = 0.30 <= x_norm <= 0.70
    in_driving_y = y_norm >= 0.45
    if in_center_x and in_driving_y:
        return 1.00
    if 0.15 <= x_norm <= 0.85 and y_norm >= 0.30:
        return 0.50
    return 0.30


def risk_level(score: float) -> tuple[str, str]:
    if score >= 0.80:
        return "severe", "urgent_repair"
    if score >= 0.60:
        return "moderate", "high_priority"
    if score >= 0.40:
        return "mild", "medium_priority"
    return "low", "low_priority"


def score_detection(
    class_code: str,
    confidence: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float, str, str]:
    bbox_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    img_area = max(1, image_width * image_height)
    ratio = bbox_area / img_area
    area_w = area_weight(ratio)
    pos_w = position_weight((x1 + x2) / 2.0, (y1 + y2) / 2.0, image_width, image_height)
    cls_w = CLASS_RISK_WEIGHT.get(class_code, 0.50)
    conf_w = max(0.0, min(1.0, confidence))
    score = 0.45 * cls_w + 0.30 * area_w + 0.15 * pos_w + 0.10 * conf_w
    severity, priority = risk_level(score)
    return ratio, area_w, pos_w, score, severity, priority


def record_from_box(
    source: str,
    frame_index: int | None,
    class_id: int,
    confidence: float,
    xyxy: Sequence[float],
    image_width: int,
    image_height: int,
) -> DetectionRecord:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    class_code = class_code_from_id(class_id)
    ratio, area_w, pos_w, score, severity, priority = score_detection(
        class_code=class_code,
        confidence=confidence,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        image_width=image_width,
        image_height=image_height,
    )
    return DetectionRecord(
        source=source,
        frame_index=frame_index,
        class_id=class_id,
        class_code=class_code,
        class_name=class_name_from_id(class_id),
        confidence=confidence,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        image_width=image_width,
        image_height=image_height,
        area_ratio=ratio,
        area_weight=area_w,
        position_weight=pos_w,
        risk_score=score,
        severity=severity,
        priority=priority,
    )


def write_csv(path: str | Path, rows: Iterable[dict[str, object]], fieldnames: Sequence[str] | None = None) -> None:
    rows = list(rows)
    path = Path(path)
    ensure_dir(path.parent)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: str | Path, data: object) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def copy_file(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)


def write_yolo_dataset_yaml(path: str | Path, dataset_root: str | Path) -> None:
    path = Path(path)
    root = Path(dataset_root)
    names = "\n".join(f"  {idx}: {name}" for idx, name in CLASS_NAMES.items())
    content = (
        f"path: {root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        f"{names}\n"
    )
    path.write_text(content, encoding="utf-8")
