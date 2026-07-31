"""Geometri kamera, Kalman filter, dan pembacaan konfigurasi kalibrasi."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class CameraCalibration:
    """Parameter intrinsik dan ekstrinsik sederhana untuk satu kamera."""

    name: str
    H_cam: float
    theta_deg: float
    fy: float
    cy: float
    sigma_m: float = 0.02

    def __post_init__(self) -> None:
        if self.H_cam <= 0 or self.fy <= 0 or self.sigma_m <= 0:
            raise ValueError("H_cam, fy, dan sigma_m harus lebih besar dari nol.")

    @property
    def theta_rad(self) -> float:
        return math.radians(self.theta_deg)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraCalibration":
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def kalibrasi_dari_referensi(
        cls, name: str, H_cam: float, fy: float, cy: float,
        y_kaki_referensi: float, y_kepala_referensi: float,
        tinggi_referensi_m: float, theta_awal_deg: float = 0.0,
    ) -> "CameraCalibration":
        """Cari theta kamera memakai satu objek referensi dengan tinggi diketahui."""
        del theta_awal_deg  # Pencarian global lebih stabil daripada tebakan awal.

        def residual(theta: float) -> float | None:
            try:
                cal = cls(name, H_cam, theta, fy, cy)
                value = estimasi_tinggi_geometris(cal, y_kepala_referensi, y_kaki_referensi)
                return value - tinggi_referensi_m if abs(value) < 50 else None
            except ValueError:
                return None

        previous_theta: float | None = None
        previous_value: float | None = None
        bracket: tuple[float, float] | None = None
        for theta_x4 in range(-120, 301):  # -30 sampai 75 derajat, langkah 0.25
            theta = theta_x4 / 4.0
            value = residual(theta)
            if value is not None and previous_value is not None and value * previous_value <= 0:
                bracket = (previous_theta, theta)  # type: ignore[arg-type]
                break
            if value is None:
                previous_theta, previous_value = None, None
            else:
                previous_theta, previous_value = theta, value
        if bracket is None:
            raise ValueError(f"[{name}] theta tidak dapat dikalibrasi; periksa data referensi.")

        low, high = bracket
        for _ in range(60):
            middle = (low + high) / 2
            if residual(low) * residual(middle) <= 0:  # type: ignore[operator]
                high = middle
            else:
                low = middle
        return cls(name, H_cam, (low + high) / 2, fy, cy)


def estimasi_tinggi_geometris(
    calibration: CameraCalibration, y_kepala_px: float, y_kaki_px: float,
) -> float:
    """Estimasi tinggi (meter) dari piksel puncak kepala dan telapak kaki."""
    if y_kaki_px <= y_kepala_px:
        raise ValueError("y_kaki_px harus lebih besar daripada y_kepala_px.")
    beta_kaki = calibration.theta_rad + math.atan((y_kaki_px - calibration.cy) / calibration.fy)
    beta_kepala = calibration.theta_rad + math.atan((y_kepala_px - calibration.cy) / calibration.fy)
    tan_kaki = math.tan(beta_kaki)
    if abs(tan_kaki) < 1e-9:
        raise ValueError(f"[{calibration.name}] sinar kaki hampir horizontal.")
    distance_m = calibration.H_cam / tan_kaki
    height_m = calibration.H_cam - distance_m * math.tan(beta_kepala)
    if not 0.3 <= height_m <= 3.0:
        raise ValueError(f"[{calibration.name}] tinggi {height_m:.3f} m tidak masuk akal.")
    return height_m


class KalmanFilterTinggiBadan:
    """Kalman filter 1D: state adalah tinggi yang konstan selama pengukuran."""

    def __init__(self, x0: float, P0: float = 1.0, Q: float = 1e-5) -> None:
        self.x, self.P, self.Q = x0, P0, Q
        self.riwayat: list[tuple[str, float, float]] = []

    def update(self, z: float, R: float, label: str = "") -> float:
        if R <= 0:
            raise ValueError("R harus lebih besar dari nol.")
        p_pred = self.P + self.Q
        gain = p_pred / (p_pred + R)
        self.x += gain * (z - self.x)
        self.P = (1 - gain) * p_pred
        self.riwayat.append((label, z, self.x))
        return self.x


@dataclass(frozen=True)
class Pengukuran:
    kalibrasi: CameraCalibration
    y_kepala_px: float
    y_kaki_px: float
    confidence: float = 1.0


def estimasi_tinggi_multi_sudut_pandang(
    daftar_pengukuran: Iterable[Pengukuran],
) -> tuple[float, float, list[dict[str, float | str]]]:
    """Fusikan satu atau lebih pengukuran. Return tinggi, std, dan riwayat."""
    measurements = list(daftar_pengukuran)
    if not measurements:
        raise ValueError("Tidak ada pengukuran.")
    raw_heights = [
        estimasi_tinggi_geometris(item.kalibrasi, item.y_kepala_px, item.y_kaki_px)
        for item in measurements
    ]
    first = measurements[0]
    kf = KalmanFilterTinggiBadan(raw_heights[0], first.kalibrasi.sigma_m ** 2)
    history = [{"camera": first.kalibrasi.name, "raw_height_m": raw_heights[0], "fused_height_m": kf.x}]
    for item, raw_height in zip(measurements[1:], raw_heights[1:]):
        # Confidence rendah menaikkan noise, sehingga pengukuran kurang dipercaya.
        confidence = max(item.confidence, 0.05)
        noise = (item.kalibrasi.sigma_m / confidence) ** 2
        fused = kf.update(raw_height, noise, item.kalibrasi.name)
        history.append({"camera": item.kalibrasi.name, "raw_height_m": raw_height, "fused_height_m": fused})
    return kf.x, math.sqrt(kf.P), history


def load_calibrations(path: str | Path) -> dict[str, CameraCalibration]:
    """Baca konfigurasi JSON: {\"cameras\": [{...}, ...]}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cameras = data.get("cameras", data) if isinstance(data, dict) else data
    if not isinstance(cameras, list):
        raise ValueError("Konfigurasi harus berisi daftar 'cameras'.")
    calibrations = [CameraCalibration.from_dict(item) for item in cameras]
    result = {item.name: item for item in calibrations}
    if len(result) != len(calibrations):
        raise ValueError("Nama kamera harus unik.")
    return result


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return output
