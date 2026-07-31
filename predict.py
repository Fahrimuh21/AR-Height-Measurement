"""Estimasi tinggi dari satu/lebih gambar yang sudah memiliki kalibrasi kamera."""

from __future__ import annotations

import argparse
from pathlib import Path

from model import create_model
from utils import Pengukuran, estimasi_tinggi_multi_sudut_pandang, load_calibrations, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimasi tinggi dengan geometri kamera + Kalman Filter")
    parser.add_argument("--weights", default="runs/train/baseline/weights/best.pt")
    parser.add_argument("--calibration", required=True, help="JSON konfigurasi kamera")
    parser.add_argument("--source", action="append", required=True, help="gambar, ulangi untuk tiap kamera")
    parser.add_argument("--camera", action="append", required=True, help="nama kamera, urutan sama dengan --source")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--output", default="runs/predict/height_result.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.source) != len(args.camera):
        raise ValueError("Jumlah --source harus sama dengan jumlah --camera.")
    calibrations = load_calibrations(args.calibration)
    model = create_model(args.weights)
    measurements: list[Pengukuran] = []
    for source, camera_name in zip(args.source, args.camera):
        if camera_name not in calibrations:
            raise KeyError(f"Kamera '{camera_name}' tidak ditemukan di konfigurasi.")
        if not Path(source).is_file():
            raise FileNotFoundError(f"Gambar tidak ditemukan: {source}")
        measurements.append(model.measurement_from_image(source, calibrations[camera_name], args.conf))

    height_m, std_m, history = estimasi_tinggi_multi_sudut_pandang(measurements)
    result = {"height_m": height_m, "height_cm": height_m * 100, "std_m": std_m, "measurements": history}
    output = save_json(result, args.output)
    print(f"Estimasi tinggi: {height_m:.3f} m ({height_m * 100:.1f} cm), ± {std_m * 100:.1f} cm")
    print(f"Detail disimpan di: {output}")


if __name__ == "__main__":
    main()
