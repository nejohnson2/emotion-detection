#!/usr/bin/env python3
"""Headless self-test -- exercises the pipeline without a camera.

Checks, in order:
  1. every module imports and both models load
  2. the tracker's IoU matching keeps stable identities
  3. EMA + dwell hysteresis suppresses single-frame label flips
  4. a full frame round-trip (landmark -> crop -> classify -> render) runs clean

Pass `--image path.jpg` to additionally run a real photo through the whole
pipeline and print the predicted emotion -- the only way to validate the
landmark-to-crop-to-classifier path end to end.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from emotion_detector.config import Config, DISPLAY_NAMES  # noqa: E402
from emotion_detector.emotion import EmotionClassifier  # noqa: E402
from emotion_detector.faces import (  # noqa: E402
    FaceLandmarkerRunner, FaceObservation, expand_to_square,
)
from emotion_detector.render import render  # noqa: E402
from emotion_detector.tracking import FaceTracker, iou  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(message)s")
logger = logging.getLogger("selftest")

PASS, FAIL = "  PASS", "  FAIL"
failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"{PASS}  {name}" + (f"  ({detail})" if detail else ""))
    else:
        print(f"{FAIL}  {name}" + (f"  ({detail})" if detail else ""))
        failures.append(name)


def test_geometry() -> None:
    print("\n[1] geometry helpers")
    check("iou identical boxes == 1", abs(iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-6)
    check("iou disjoint boxes == 0", iou((0, 0, 10, 10), (50, 50, 60, 60)) == 0.0)
    check("iou half overlap ~= 1/3",
          abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-6)

    box = expand_to_square((100, 100, 140, 180), 0.2, 640, 480)
    w, h = box[2] - box[0], box[3] - box[1]
    check("expand_to_square is square", abs(w - h) <= 1, f"{w}x{h}")
    check("expand_to_square adds margin", w > 80, f"width {w} > 80")

    clamped = expand_to_square((0, 0, 40, 80), 0.5, 640, 480)
    check("expand_to_square clamps to frame",
          clamped[0] >= 0 and clamped[1] >= 0 and clamped[2] <= 640,
          str(clamped))


def test_tracking() -> None:
    print("\n[2] tracker identity")
    labels = ["Anger", "Contempt", "Disgust", "Fear",
              "Happiness", "Neutral", "Sadness", "Surprise"]
    tracker = FaceTracker(labels, max_missing_frames=3)

    def obs(x: int) -> FaceObservation:
        return FaceObservation(landmarks=np.zeros((478, 2), np.float32),
                               bbox=(x, 100, x + 100, 200))

    first = tracker.update([obs(0), obs(300)])
    check("two faces -> two tracks", len(first) == 2)
    ids = {t.track_id for t in first}

    # Drift both faces slightly; identities must survive.
    for step in range(1, 6):
        moved = tracker.update([obs(step * 5), obs(300 + step * 5)])
    check("ids stable while drifting", {t.track_id for t in moved} == ids,
          f"{sorted(ids)} -> {sorted(t.track_id for t in moved)}")

    # A face leaves; its track should linger then expire.
    tracker.update([obs(25)])
    check("track survives brief occlusion", len(tracker.tracks) == 2)
    for _ in range(4):
        tracker.update([obs(25)])
    check("track expires after max_missing_frames", len(tracker.tracks) == 1)


def test_smoothing() -> None:
    print("\n[3] temporal smoothing / hysteresis")
    labels = ["Anger", "Contempt", "Disgust", "Fear",
              "Happiness", "Neutral", "Sadness", "Surprise"]
    tracker = FaceTracker(labels, ema_alpha=0.35, dwell_frames=6,
                          min_confidence=0.40)
    obs = FaceObservation(landmarks=np.zeros((478, 2), np.float32),
                          bbox=(0, 0, 100, 100))
    (track,) = tracker.update([obs])

    def onehot(idx: int, peak: float = 0.9) -> np.ndarray:
        v = np.full(8, (1 - peak) / 7, dtype=np.float32)
        v[idx] = peak
        return v

    happy, sad = labels.index("Happiness"), labels.index("Sadness")

    for _ in range(12):
        tracker.observe_probs(track, onehot(happy))
    check("settles on dominant class", track.label == "Happiness", str(track.label))

    # Two stray frames of the wrong class must NOT flip the display.
    for _ in range(2):
        tracker.observe_probs(track, onehot(sad))
    check("ignores 2-frame spike", track.label == "Happiness", str(track.label))

    # A sustained change should eventually take.
    for _ in range(20):
        tracker.observe_probs(track, onehot(sad))
    check("accepts sustained change", track.label == "Sadness", str(track.label))

    # Low-confidence noise should not set a label on a fresh track.
    fresh = FaceTracker(labels, dwell_frames=6, min_confidence=0.40)
    (t2,) = fresh.update([obs])
    for _ in range(30):
        fresh.observe_probs(t2, np.full(8, 1 / 8, dtype=np.float32))
    check("uniform noise leaves label unset", t2.label is None, str(t2.label))


def test_pipeline(cfg: Config, image: Path | None) -> None:
    print("\n[4] end-to-end pipeline")
    classifier = EmotionClassifier(cfg.emotion_model, cfg.crop_margin,
                                   cfg.suppress_classes)
    check("emotion model loaded", len(classifier.labels) == 8,
          ", ".join(classifier.labels))

    masked = classifier._apply_suppression(np.full(8, 1 / 8, dtype=np.float32))
    idx = [classifier.labels.index(c) for c in cfg.suppress_classes]
    check("suppressed classes zeroed", all(masked[i] == 0.0 for i in idx),
          f"suppressed={list(cfg.suppress_classes)}")
    check("suppressed probs renormalise", abs(float(masked.sum()) - 1.0) < 1e-5,
          f"sum={masked.sum():.4f}")

    degenerate = np.zeros(8, dtype=np.float32)
    for i in idx:
        degenerate[i] = 1.0 / max(1, len(idx))
    safe = classifier._apply_suppression(degenerate)
    check("all-suppressed input does not divide by zero",
          np.isfinite(safe).all() and abs(float(safe.sum()) - 1.0) < 1e-5)

    landmarker = FaceLandmarkerRunner(cfg.landmarker_path, max_faces=cfg.max_faces)
    tracker = FaceTracker(classifier.labels)

    # Synthetic frame: exercises the zero-face path without crashing.
    blank = np.zeros((480, 640, 3), np.uint8)
    obs = landmarker.detect(blank, 0)
    check("blank frame -> no faces, no crash", obs == [])
    render(blank, tracker.update(obs), classifier.labels, "contours", True, True, 0.0)
    check("render survives empty track list", True)

    if image is None:
        print("       (no --image given; skipping real-face validation)")
        landmarker.close()
        return

    bgr = cv2.imread(str(image))
    if bgr is None:
        check(f"read {image}", False, "cv2.imread returned None")
        landmarker.close()
        return

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t0 = time.perf_counter()
    obs = landmarker.detect(rgb, 1)
    detect_ms = (time.perf_counter() - t0) * 1000
    check("face detected in photo", len(obs) > 0, f"{len(obs)} face(s), {detect_ms:.0f}ms")
    if not obs:
        landmarker.close()
        return

    check("478 landmarks returned", obs[0].landmarks.shape == (478, 2),
          str(obs[0].landmarks.shape))

    tracks = tracker.update(obs)
    t0 = time.perf_counter()
    probs = classifier.predict(rgb, [t.bbox for t in tracks])
    infer_ms = (time.perf_counter() - t0) * 1000
    check("classifier returned probabilities",
          all(p is not None for p in probs), f"{infer_ms:.0f}ms")

    for track, p in zip(tracks, probs):
        for _ in range(10):  # push past the dwell threshold
            tracker.observe_probs(track, p)
        ranked = sorted(zip(classifier.labels, p), key=lambda kv: -kv[1])
        top = ", ".join(f"{k}={v * 100:.1f}%" for k, v in ranked[:3])
        print(f"       track {track.track_id}: {DISPLAY_NAMES.get(track.label)}  [{top}]")

    out = render(bgr, tracks, classifier.labels, "contours", True, True, 30.0)
    dest = Path("selftest_output.jpg")
    cv2.imwrite(str(dest), out)
    check("annotated frame written", dest.is_file(), str(dest))
    landmarker.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, default=None,
                   help="optional photo with a face, for full-path validation")
    args = p.parse_args()

    cfg = Config()
    print("=" * 62)
    print("emotion-detector self-test")
    print("=" * 62)

    test_geometry()
    test_tracking()
    test_smoothing()
    test_pipeline(cfg, args.image)

    print("\n" + "=" * 62)
    if failures:
        print(f"FAILED ({len(failures)}): " + ", ".join(failures))
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
