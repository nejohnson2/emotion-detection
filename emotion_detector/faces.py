"""MediaPipe Face Landmarker wrapper.

Turns a video frame into a list of `FaceObservation`s: pixel-space landmarks
plus the bounding box we hand to the emotion classifier.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

logger = logging.getLogger(__name__)

BBox = tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels


@dataclass
class FaceObservation:
    """One face detected in one frame (no identity across frames yet)."""

    landmarks: np.ndarray  # (N, 2) float32, pixel coordinates
    bbox: BBox             # tight box around the landmarks

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _clamp_bbox(x1: float, y1: float, x2: float, y2: float,
                w: int, h: int) -> BBox:
    return (
        max(0, int(round(x1))),
        max(0, int(round(y1))),
        min(w, int(round(x2))),
        min(h, int(round(y2))),
    )


def expand_to_square(bbox: BBox, margin: float, w: int, h: int) -> BBox:
    """Grow a box by `margin` on each side and square it up.

    AffectNet-trained models expect a roughly square, slightly-padded face
    crop; feeding them the raw landmark box (which is tight and portrait
    shaped) measurably degrades predictions.
    """
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin)
    half = side / 2.0
    return _clamp_bbox(cx - half, cy - half, cx + half, cy + half, w, h)


class FaceLandmarkerRunner:
    """Thin stateful wrapper around the MediaPipe Tasks face landmarker."""

    def __init__(
        self,
        model_path: Path,
        max_faces: int = 5,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Face landmarker model not found at {model_path}. "
                "Run `make models` (or scripts/download_models.py) first."
            )
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,  # unused; costs a second model head
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        logger.info("Face landmarker ready (max_faces=%d) from %s",
                    max_faces, model_path)

    def detect(self, rgb_frame: np.ndarray, timestamp_ms: int) -> list[FaceObservation]:
        """Detect faces in an RGB frame. Timestamps must strictly increase."""
        h, w = rgb_frame.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(rgb_frame))
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        observations: list[FaceObservation] = []
        for face in result.face_landmarks:
            pts = np.array([(lm.x * w, lm.y * h) for lm in face], dtype=np.float32)
            # Landmarks can sit slightly outside the frame when a face is at
            # the edge; clamp so the bbox stays usable.
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            bbox = _clamp_bbox(x1, y1, x2, y2, w, h)
            if bbox[2] - bbox[0] < 2 or bbox[3] - bbox[1] < 2:
                continue
            observations.append(FaceObservation(landmarks=pts, bbox=bbox))
        return observations

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceLandmarkerRunner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
