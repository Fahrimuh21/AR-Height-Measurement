"""Deteksi tubuh dan adaptor ke pipeline estimasi tinggi."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO

from utils import CameraCalibration, Pengukuran


@dataclass(frozen=True)
class PersonBox:
    y_head_px: float
    y_foot_px: float
    confidence: float


class HeightEstimationModel:
    """Gunakan bbox model YOLO sebagai titik kepala dan kaki pendekatan awal."""

    def __init__(self, weights: str = "yolov8n.pt") -> None:
        self.detector = YOLO(weights)

    def detect_person(self, image: str | Path, confidence: float = 0.35) -> PersonBox:
        result = self.detector.predict(source=str(image), conf=confidence, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            raise ValueError(f"Tidak ada objek terdeteksi pada: {image}")
        boxes = result.boxes
        # Dataset memakai satu subjek; pilih bbox dengan area terbesar.
        xyxy = boxes.xyxy.cpu().tolist()
        scores = boxes.conf.cpu().tolist()
        index = max(range(len(xyxy)), key=lambda i: (xyxy[i][2] - xyxy[i][0]) * (xyxy[i][3] - xyxy[i][1]))
        return PersonBox(y_head_px=xyxy[index][1], y_foot_px=xyxy[index][3], confidence=scores[index])

    def measurement_from_image(
        self, image: str | Path, calibration: CameraCalibration, confidence: float = 0.35,
    ) -> Pengukuran:
        box = self.detect_person(image, confidence)
        return Pengukuran(calibration, box.y_head_px, box.y_foot_px, box.confidence)


def create_model(weights: str = "yolov8n.pt") -> HeightEstimationModel:
    return HeightEstimationModel(weights)
