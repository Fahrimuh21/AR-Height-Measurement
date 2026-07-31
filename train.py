"""Training baseline YOLOv8 untuk dataset yang sudah dibersihkan."""

from __future__ import annotations

import argparse
from pathlib import Path

from dataset import inspect_dataset
from model import create_model
from utils import ensure_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline YOLOv8")
    parser.add_argument("--data", default="stunting.yaml", help="path file YAML dataset")
    parser.add_argument("--weights", default="yolov8n.pt", help="model pretrained atau checkpoint .pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu", help="cpu, 0, atau cuda:0")
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="baseline")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_file(args.data)
    reports = inspect_dataset()
    if any(report.missing_labels or report.invalid_labels for report in reports):
        raise RuntimeError("Dataset tidak valid; jalankan `python dataset.py` untuk detail.")
    if not any(report.images for report in reports if report.split == "train"):
        raise RuntimeError("Split train kosong.")

    model = create_model(args.weights)
    model.detector.train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=True,
        patience=15,
        seed=42,
    )


if __name__ == "__main__":
    main()
