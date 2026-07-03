from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from road_damage_utils import CLASS_MAP, IMAGE_EXTENSIONS, copy_file, ensure_dir, save_json, write_yolo_dataset_yaml


@dataclass
class VocObject:
    class_code: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass
class Sample:
    image_path: Path
    xml_path: Path
    width: int
    height: int
    objects: list[VocObject]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare RDD2022 VOC data for YOLO training.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"), help="Raw RDD2022 directory.")
    parser.add_argument("--out", type=Path, default=Path("data"), help="Prepared YOLO dataset directory.")
    parser.add_argument("--max-images", type=int, default=5000, help="Maximum samples to export. Use 0 for all.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--include-empty", action="store_true", help="Keep images with no target damage class.")
    parser.add_argument("--clean", action="store_true", help="Clean prepared images/labels before exporting.")
    return parser.parse_args()


def find_images(raw_dir: Path) -> dict[str, list[Path]]:
    image_index: dict[str, list[Path]] = {}
    for path in raw_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_index.setdefault(path.stem, []).append(path)
    return image_index


def choose_image(xml_path: Path, candidates: list[Path]) -> Path | None:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    xml_parts = set(part.lower() for part in xml_path.parts)
    return max(candidates, key=lambda p: len(xml_parts.intersection(part.lower() for part in p.parts)))


def read_image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as img:
        return img.size


def int_text(parent: ET.Element | None, name: str, default: int = 0) -> int:
    if parent is None:
        return default
    node = parent.find(name)
    if node is None or node.text is None:
        return default
    try:
        return int(float(node.text))
    except ValueError:
        return default


def parse_voc_xml(xml_path: Path, image_path: Path) -> tuple[int, int, list[VocObject]]:
    root = ET.parse(xml_path).getroot()
    size_node = root.find("size")
    width = int_text(size_node, "width")
    height = int_text(size_node, "height")
    if width <= 0 or height <= 0:
        width, height = read_image_size(image_path)

    objects: list[VocObject] = []
    for obj in root.findall("object"):
        name_node = obj.find("name")
        class_code = (name_node.text or "").strip() if name_node is not None else ""
        if class_code not in CLASS_MAP:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        xmin = max(0.0, min(float(int_text(box, "xmin")), float(width)))
        ymin = max(0.0, min(float(int_text(box, "ymin")), float(height)))
        xmax = max(0.0, min(float(int_text(box, "xmax")), float(width)))
        ymax = max(0.0, min(float(int_text(box, "ymax")), float(height)))
        if xmax <= xmin or ymax <= ymin:
            continue
        objects.append(VocObject(class_code=class_code, xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax))
    return width, height, objects


def collect_samples(raw_dir: Path, include_empty: bool) -> tuple[list[Sample], dict[str, int]]:
    image_index = find_images(raw_dir)
    xml_paths = sorted(raw_dir.rglob("*.xml"))
    stats = {
        "xml_files": len(xml_paths),
        "matched_images": 0,
        "missing_images": 0,
        "kept_samples": 0,
        "skipped_empty": 0,
    }
    samples: list[Sample] = []
    for xml_path in xml_paths:
        image_path = choose_image(xml_path, image_index.get(xml_path.stem, []))
        if image_path is None:
            stats["missing_images"] += 1
            continue
        stats["matched_images"] += 1
        width, height, objects = parse_voc_xml(xml_path, image_path)
        if not objects and not include_empty:
            stats["skipped_empty"] += 1
            continue
        samples.append(Sample(image_path=image_path, xml_path=xml_path, width=width, height=height, objects=objects))
    stats["kept_samples"] = len(samples)
    return samples, stats


def balanced_limit(samples: list[Sample], max_images: int, seed: int) -> list[Sample]:
    if max_images <= 0 or len(samples) <= max_images:
        return samples
    rng = random.Random(seed)
    buckets: dict[str, list[Sample]] = {code: [] for code in CLASS_MAP}
    rest: list[Sample] = []
    for sample in samples:
        if sample.objects:
            buckets[sample.objects[0].class_code].append(sample)
        else:
            rest.append(sample)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    rng.shuffle(rest)

    selected: list[Sample] = []
    while len(selected) < max_images and any(buckets.values()):
        for code in CLASS_MAP:
            if len(selected) >= max_images:
                break
            if buckets[code]:
                selected.append(buckets[code].pop())
    while len(selected) < max_images and rest:
        selected.append(rest.pop())
    rng.shuffle(selected)
    return selected


def split_samples(samples: list[Sample], val_ratio: float, test_ratio: float, seed: int) -> dict[str, list[Sample]]:
    rng = random.Random(seed)
    items = list(samples)
    rng.shuffle(items)
    total = len(items)
    test_count = int(total * test_ratio)
    val_count = int(total * val_ratio)
    return {
        "test": items[:test_count],
        "val": items[test_count : test_count + val_count],
        "train": items[test_count + val_count :],
    }


def clean_prepared_dirs(out_dir: Path) -> None:
    targets = [
        out_dir / "images" / "train",
        out_dir / "images" / "val",
        out_dir / "images" / "test",
        out_dir / "labels" / "train",
        out_dir / "labels" / "val",
        out_dir / "labels" / "test",
        out_dir / "labels" / "train.cache",
        out_dir / "labels" / "val.cache",
        out_dir / "labels" / "test.cache",
    ]
    resolved_out = out_dir.resolve()
    for target in targets:
        resolved_target = target.resolve()
        if resolved_out not in resolved_target.parents and resolved_target != resolved_out:
            raise RuntimeError(f"Refusing to clean outside output directory: {target}")
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()


def yolo_line(obj: VocObject, width: int, height: int) -> str:
    class_id = CLASS_MAP[obj.class_code]
    x_center = ((obj.xmin + obj.xmax) / 2.0) / width
    y_center = ((obj.ymin + obj.ymax) / 2.0) / height
    box_width = (obj.xmax - obj.xmin) / width
    box_height = (obj.ymax - obj.ymin) / height
    return f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"


def export_split(split_name: str, samples: list[Sample], out_dir: Path) -> dict[str, int]:
    image_out = ensure_dir(out_dir / "images" / split_name)
    label_out = ensure_dir(out_dir / "labels" / split_name)
    class_counts = {code: 0 for code in CLASS_MAP}
    for idx, sample in enumerate(samples):
        image_name = f"{sample.image_path.stem}_{idx:06d}{sample.image_path.suffix.lower()}"
        label_name = Path(image_name).with_suffix(".txt").name
        copy_file(sample.image_path, image_out / image_name)
        lines = []
        for obj in sample.objects:
            class_counts[obj.class_code] += 1
            lines.append(yolo_line(obj, sample.width, sample.height))
        (label_out / label_name).write_text("\n".join(lines), encoding="utf-8")
    return class_counts


def main() -> None:
    args = parse_args()
    raw_dir = args.raw
    out_dir = args.out
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")
    if args.clean:
        clean_prepared_dirs(out_dir)

    samples, stats = collect_samples(raw_dir, include_empty=args.include_empty)
    samples = balanced_limit(samples, max_images=args.max_images, seed=args.seed)
    splits = split_samples(samples, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed)

    split_stats: dict[str, dict[str, int]] = {}
    for split_name, split_samples_list in splits.items():
        class_counts = export_split(split_name, split_samples_list, out_dir)
        split_stats[split_name] = {"images": len(split_samples_list), **class_counts}

    write_yolo_dataset_yaml(out_dir / "road_damage.yaml", out_dir)
    save_json(
        out_dir / "dataset_summary.json",
        {
            "raw_dir": str(raw_dir),
            "out_dir": str(out_dir),
            "max_images": args.max_images,
            "stats": stats,
            "split_stats": split_stats,
        },
    )

    print("Dataset prepared.")
    print(f"  samples exported: {len(samples)}")
    for split_name, split_info in split_stats.items():
        print(f"  {split_name}: {split_info}")
    print(f"  yaml: {out_dir / 'road_damage.yaml'}")


if __name__ == "__main__":
    main()
