"""Face tracking and temporal label stabilisation.

Two problems this module solves:

1. MediaPipe returns faces in no guaranteed order, so per-person smoothing
   state needs an identity to attach to. A greedy IoU matcher supplies it.
2. Raw per-frame predictions flicker badly. We keep an EMA over the softmax
   and only swap the displayed word once a challenger has held the argmax for
   `dwell_frames` consecutive frames at sufficient confidence -- otherwise the
   label strobes and reads as broken.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import count

import numpy as np

from .faces import BBox, FaceObservation

logger = logging.getLogger(__name__)


def iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class FaceTrack:
    """One person, persisted across frames."""

    track_id: int
    bbox: BBox
    landmarks: np.ndarray
    probs: np.ndarray | None = None       # smoothed softmax
    label: str | None = None              # currently displayed class
    candidate: str | None = None          # class challenging the display
    candidate_streak: int = 0
    missing: int = 0
    age: int = 0

    @property
    def confidence(self) -> float:
        if self.probs is None or self.label is None:
            return 0.0
        return float(self.probs.max())


class FaceTracker:
    """Greedy IoU tracker with per-track EMA smoothing and dwell hysteresis."""

    def __init__(
        self,
        labels: list[str],
        ema_alpha: float = 0.35,
        dwell_frames: int = 6,
        min_confidence: float = 0.40,
        max_missing_frames: int = 15,
        min_iou: float = 0.30,
    ) -> None:
        self.labels = labels
        self.ema_alpha = ema_alpha
        self.dwell_frames = dwell_frames
        self.min_confidence = min_confidence
        self.max_missing_frames = max_missing_frames
        self.min_iou = min_iou
        self._ids = count(1)
        self.tracks: list[FaceTrack] = []

    def _match(
        self, observations: list[FaceObservation]
    ) -> tuple[dict[int, int], list[int]]:
        """Greedy highest-IoU assignment of observations to existing tracks."""
        pairs = [
            (iou(track.bbox, obs.bbox), t_idx, o_idx)
            for t_idx, track in enumerate(self.tracks)
            for o_idx, obs in enumerate(observations)
        ]
        pairs.sort(reverse=True)

        assigned: dict[int, int] = {}  # track index -> observation index
        used_obs: set[int] = set()
        for score, t_idx, o_idx in pairs:
            if score < self.min_iou:
                break
            if t_idx in assigned or o_idx in used_obs:
                continue
            assigned[t_idx] = o_idx
            used_obs.add(o_idx)

        unmatched = [i for i in range(len(observations)) if i not in used_obs]
        return assigned, unmatched

    def update(self, observations: list[FaceObservation]) -> list[FaceTrack]:
        """Advance tracks by one frame. Returns the currently visible tracks."""
        assigned, unmatched = self._match(observations)

        for t_idx, track in enumerate(self.tracks):
            if t_idx in assigned:
                obs = observations[assigned[t_idx]]
                track.bbox = obs.bbox
                track.landmarks = obs.landmarks
                track.missing = 0
                track.age += 1
            else:
                track.missing += 1

        for o_idx in unmatched:
            obs = observations[o_idx]
            self.tracks.append(
                FaceTrack(track_id=next(self._ids), bbox=obs.bbox,
                          landmarks=obs.landmarks)
            )

        dropped = [t for t in self.tracks if t.missing > self.max_missing_frames]
        if dropped:
            logger.debug("Dropping tracks: %s", [t.track_id for t in dropped])
        self.tracks = [t for t in self.tracks if t.missing <= self.max_missing_frames]

        return [t for t in self.tracks if t.missing == 0]

    def observe_probs(self, track: FaceTrack, probs: np.ndarray | None) -> None:
        """Fold a new prediction into a track's smoothed state."""
        if probs is None:
            return
        probs = np.asarray(probs, dtype=np.float32)
        if track.probs is None:
            track.probs = probs.copy()
        else:
            a = self.ema_alpha
            track.probs = a * probs + (1.0 - a) * track.probs

        top = self.labels[int(np.argmax(track.probs))]
        confidence = float(track.probs.max())

        if top == track.label:
            # Incumbent still winning; reset any pending challenger.
            track.candidate = None
            track.candidate_streak = 0
            return

        if top == track.candidate:
            track.candidate_streak += 1
        else:
            track.candidate = top
            track.candidate_streak = 1

        ready = track.candidate_streak >= self.dwell_frames
        if ready and confidence >= self.min_confidence:
            track.label = top
            track.candidate = None
            track.candidate_streak = 0
