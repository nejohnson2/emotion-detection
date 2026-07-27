"""OpenCV overlay drawing: face mesh, emotion label, optional score bars."""

from __future__ import annotations

import numpy as np

try:  # OpenCV 5 moved the legacy aliases around; both spellings exist in 4.x.
    import cv2
except ImportError as exc:  # pragma: no cover
    raise SystemExit("opencv-python is required: pip install -r requirements.txt") from exc

from .config import DISPLAY_NAMES, EMOTION_COLORS
from .mesh_topology import CONTOURS
from .tracking import FaceTrack

FONT = cv2.FONT_HERSHEY_SIMPLEX
NEUTRAL_GREY = (190, 190, 190)


def _color_for(label: str | None) -> tuple[int, int, int]:
    return EMOTION_COLORS.get(label or "", NEUTRAL_GREY)


def draw_mesh(frame: np.ndarray, landmarks: np.ndarray, color, style: str) -> None:
    if style == "none":
        return
    if style == "points":
        for x, y in landmarks.astype(np.int32):
            cv2.circle(frame, (int(x), int(y)), 1, color, -1, lineType=cv2.LINE_AA)
        return

    # contours
    n = len(landmarks)
    pts = landmarks.astype(np.int32)
    for loop, closed in CONTOURS:
        if max(loop) >= n:
            continue  # model returned fewer landmarks than this loop needs
        poly = pts[loop].reshape(-1, 1, 2)
        cv2.polylines(frame, [poly], closed, color, 1, lineType=cv2.LINE_AA)


def draw_label(frame: np.ndarray, track: FaceTrack, color,
               show_confidence: bool = True) -> None:
    """Draw the emotion word in a filled chip above the face."""
    if track.label is None:
        text = "..."
    else:
        text = DISPLAY_NAMES.get(track.label, track.label.upper())
        if show_confidence:
            text = f"{text}  {track.confidence * 100:.0f}%"

    x1, y1, x2, y2 = track.bbox
    scale = max(0.6, min(1.4, (x2 - x1) / 260.0))
    thickness = 2 if scale >= 0.9 else 1
    (tw, th), baseline = cv2.getTextSize(text, FONT, scale, thickness)

    pad = 8
    chip_h = th + baseline + 2 * pad
    # Prefer above the face; drop below if there is no room at the top.
    top = y1 - chip_h - 6
    if top < 0:
        top = min(y2 + 6, frame.shape[0] - chip_h - 1)
    left = max(0, min(x1, frame.shape[1] - tw - 2 * pad - 1))

    overlay = frame.copy()
    cv2.rectangle(overlay, (left, top), (left + tw + 2 * pad, top + chip_h),
                  color, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, text, (left + pad, top + pad + th), FONT, scale,
                (20, 20, 20), thickness, lineType=cv2.LINE_AA)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, lineType=cv2.LINE_AA)


def draw_scores(frame: np.ndarray, track: FaceTrack, labels: list[str]) -> None:
    """Small horizontal probability bars beside the face (debug view)."""
    if track.probs is None:
        return
    x1, y1, x2, y2 = track.bbox
    bar_w, bar_h, gap = 110, 13, 4
    left = x2 + 8
    if left + bar_w + 78 > frame.shape[1]:
        left = max(0, x1 - bar_w - 78)

    for i, (label, p) in enumerate(zip(labels, track.probs)):
        top = y1 + i * (bar_h + gap)
        if top + bar_h >= frame.shape[0]:
            break
        cv2.rectangle(frame, (left, top), (left + bar_w, top + bar_h),
                      (60, 60, 60), -1)
        cv2.rectangle(frame, (left, top), (left + int(bar_w * float(p)), top + bar_h),
                      EMOTION_COLORS.get(label, NEUTRAL_GREY), -1)
        cv2.putText(frame, f"{label[:4]} {p * 100:3.0f}",
                    (left + bar_w + 5, top + bar_h - 2), FONT, 0.42,
                    (235, 235, 235), 1, lineType=cv2.LINE_AA)


def draw_hud(frame: np.ndarray, fps: float, n_faces: int) -> None:
    text = f"{fps:5.1f} FPS | {n_faces} face{'s' if n_faces != 1 else ''}"
    cv2.putText(frame, text, (12, 26), FONT, 0.6, (0, 0, 0), 3, lineType=cv2.LINE_AA)
    cv2.putText(frame, text, (12, 26), FONT, 0.6, (240, 240, 240), 1,
                lineType=cv2.LINE_AA)
    hint = "q/ESC quit  |  m mesh  |  s scores"
    cv2.putText(frame, hint, (12, frame.shape[0] - 12), FONT, 0.45,
                (0, 0, 0), 3, lineType=cv2.LINE_AA)
    cv2.putText(frame, hint, (12, frame.shape[0] - 12), FONT, 0.45,
                (180, 180, 180), 1, lineType=cv2.LINE_AA)


def render(frame: np.ndarray, tracks: list[FaceTrack], labels: list[str],
           mesh_style: str = "contours", show_scores: bool = False,
           show_fps: bool = True, fps: float = 0.0) -> np.ndarray:
    for track in tracks:
        color = _color_for(track.label)
        draw_mesh(frame, track.landmarks, color, mesh_style)
        draw_label(frame, track, color)
        if show_scores:
            draw_scores(frame, track, labels)
    if show_fps:
        draw_hud(frame, fps, len(tracks))
    return frame
