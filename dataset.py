"""Validasi ringan untuk dataset YOLO format gambar/label."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SPLITS = ("train", "valid", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class DatasetReport:
    split: str
    images: int
    labels: int
    missing_labels: tuple[str, ...]
    invalid_labels: tuple[str, ...]


def _is_valid_yolo_label(label_path: Path, num_classes: int = 2) -> bool:
    """Pastikan setiap baris label adalah `class x_center y_center width height`."""
    try:
        lines = [line.strip() for line in label_path.read_text().splitlines() if line.strip()]
    except UnicodeDecodeError:
        return False
    if not lines:
        return False

    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            return False
        try:
            class_id = int(parts[0])
            values = [float(value) for value in parts[1:]]
        except ValueError:
            return False
        if not 0 <= class_id < num_classes or any(not 0.0 <= value <= 1.0 for value in values):
            return False
    return True


def inspect_dataset(root: str | Path = "dataset", num_classes: int = 2) -> list[DatasetReport]:
    root = Path(root)
    reports: list[DatasetReport] = []
    for split in SPLITS:
        image_dir, label_dir = root / split / "images", root / split / "labels"
        images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
        labels = sorted(label_dir.glob("*.txt"))
        missing = tuple(image.name for image in images if not (label_dir / f"{image.stem}.txt").exists())
        invalid = tuple(label.name for label in labels if not _is_valid_yolo_label(label, num_classes))
        reports.append(DatasetReport(split, len(images), len(labels), missing, invalid))
    return reports


def main() -> None:
    reports = inspect_dataset()
    for report in reports:
        print(f"{report.split}: {report.images} images, {report.labels} labels")
        if report.missing_labels:
            print("  missing labels:", ", ".join(report.missing_labels))
        if report.invalid_labels:
            print("  invalid labels:", ", ".join(report.invalid_labels))
    if any(report.missing_labels or report.invalid_labels for report in reports):
        raise SystemExit("Dataset belum valid. Perbaiki label sebelum training.")


if __name__ == "__main__":
    main()
