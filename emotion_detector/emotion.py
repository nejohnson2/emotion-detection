"""Emotion classification head (HSEmotion / EfficientNet-B0, AffectNet, ONNX).

The model consumes an RGB face crop -- HSEmotion's own preprocessing applies
ImageNet mean/std in RGB channel order, so passing OpenCV's native BGR silently
degrades accuracy rather than erroring. All crops here stay RGB end to end.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .faces import BBox, expand_to_square

logger = logging.getLogger(__name__)

HSEMOTION_CACHE = Path.home() / ".hsemotion"
_MODEL_URL = (
    "https://github.com/HSE-asavchenko/face-emotion-recognition/blob/main/"
    "models/affectnet_emotions/onnx/{name}.onnx?raw=true"
)


def model_cache_path(model_name: str) -> Path:
    return HSEMOTION_CACHE / f"{model_name}.onnx"


class EmotionClassifier:
    """Batched 8-way emotion classifier over face crops."""

    def __init__(self, model_name: str = "enet_b0_8_best_vgaf",
                 crop_margin: float = 0.20,
                 suppress_classes: tuple[str, ...] = ()) -> None:
        # hsemotion-onnx 0.3.1 ships a broken lazy download (it calls
        # urllib.request after a bare `import urllib`, which raises
        # AttributeError). We pre-seed its cache in scripts/download_models.py,
        # so fail loudly here rather than letting users hit that traceback.
        cached = model_cache_path(model_name)
        if not cached.is_file():
            raise FileNotFoundError(
                f"Emotion model not found at {cached}.\n"
                "Run `make models` (or scripts/download_models.py) first.\n"
                f"Direct URL: {_MODEL_URL.format(name=model_name)}"
            )

        from hsemotion_onnx.facial_emotions import HSEmotionRecognizer

        self._model = HSEmotionRecognizer(model_name=model_name)
        self.crop_margin = crop_margin
        self.labels: list[str] = [
            self._model.idx_to_class[i] for i in sorted(self._model.idx_to_class)
        ]
        unknown = set(suppress_classes) - set(self.labels)
        if unknown:
            raise ValueError(f"Unknown class(es) to suppress: {sorted(unknown)}. "
                             f"Available: {self.labels}")
        self._suppressed = np.array(
            [i for i, name in enumerate(self.labels) if name in suppress_classes],
            dtype=np.int64,
        )
        logger.info("Emotion model '%s' ready (%d classes, %dpx input)",
                    model_name, len(self.labels), self._model.img_size)
        if self._suppressed.size:
            logger.info("Suppressing class(es): %s", ", ".join(suppress_classes))

    def _apply_suppression(self, probs: np.ndarray) -> np.ndarray:
        if not self._suppressed.size:
            return probs
        probs = probs.copy()
        probs[self._suppressed] = 0.0
        total = probs.sum()
        # If suppressed classes held all the mass, fall back to uniform rather
        # than dividing by zero -- the dwell/confidence gate rejects it anyway.
        if total <= 1e-8:
            probs[:] = 1.0 / len(probs)
            return probs
        return probs / total

    @staticmethod
    def crop(rgb_frame: np.ndarray, bbox: BBox, margin: float) -> np.ndarray | None:
        h, w = rgb_frame.shape[:2]
        x1, y1, x2, y2 = expand_to_square(bbox, margin, w, h)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        return rgb_frame[y1:y2, x1:x2]

    def predict(self, rgb_frame: np.ndarray,
                bboxes: list[BBox]) -> list[np.ndarray | None]:
        """Return a softmax vector per bbox (None where the crop was unusable).

        All valid crops go through a single batched ONNX call -- with five
        faces that is ~23ms versus ~39ms one at a time.
        """
        if not bboxes:
            return []

        crops: list[np.ndarray] = []
        slots: list[int] = []
        for i, bbox in enumerate(bboxes):
            crop = self.crop(rgb_frame, bbox, self.crop_margin)
            if crop is not None and crop.size:
                crops.append(np.ascontiguousarray(crop))
                slots.append(i)

        results: list[np.ndarray | None] = [None] * len(bboxes)
        if not crops:
            return results

        _, scores = self._model.predict_multi_emotions(crops, logits=False)
        scores = np.asarray(scores, dtype=np.float32)
        n_classes = len(self.labels)
        for slot, row in zip(slots, scores):
            # *_mtl variants append valence/arousal after the class scores.
            results[slot] = self._apply_suppression(row[:n_classes])
        return results
