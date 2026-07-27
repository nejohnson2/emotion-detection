"""Main capture loop for the emotion detector kiosk."""

from __future__ import annotations

import logging
import sys
import time
from collections import deque

import cv2

from .config import Config, config_from_args
from .emotion import EmotionClassifier
from .faces import FaceLandmarkerRunner
from .render import render
from .tracking import FaceTracker

logger = logging.getLogger("emotion_detector")


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def open_camera(cfg: Config) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(cfg.camera)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera {cfg.camera}. On macOS, grant camera access to "
            "your terminal in System Settings > Privacy & Security > Camera."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)
    actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
              int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    logger.info("Camera %d open at %dx%d (requested %dx%d)",
                cfg.camera, *actual, cfg.frame_width, cfg.frame_height)
    return cap


def run(cfg: Config) -> int:
    setup_logging(cfg.log_level)
    logger.info("Config: %s", cfg.to_dict())

    classifier = EmotionClassifier(cfg.emotion_model, cfg.crop_margin,
                                   cfg.suppress_classes)
    tracker = FaceTracker(
        labels=classifier.labels,
        ema_alpha=cfg.ema_alpha,
        dwell_frames=cfg.dwell_frames,
        min_confidence=cfg.min_confidence,
        max_missing_frames=cfg.max_missing_frames,
        min_iou=cfg.min_track_iou,
    )
    landmarker = FaceLandmarkerRunner(
        model_path=cfg.landmarker_path,
        max_faces=cfg.max_faces,
        min_detection_confidence=cfg.min_face_detection_confidence,
        min_presence_confidence=cfg.min_face_presence_confidence,
        min_tracking_confidence=cfg.min_tracking_confidence,
    )
    cap = open_camera(cfg)

    mesh_style = cfg.mesh_style
    show_scores = cfg.show_scores
    frame_times: deque[float] = deque(maxlen=30)
    frame_index = 0
    headless = cfg.benchmark > 0
    stage_totals = {"landmark": 0.0, "emotion": 0.0, "render": 0.0}
    start = time.perf_counter()

    if headless:
        logger.info("Benchmark mode: %d frames, no window.", cfg.benchmark)
    else:
        logger.info("Running. Press q or ESC to quit, m to cycle mesh, s for scores.")
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                logger.warning("Frame grab failed; stopping.")
                break
            t0 = time.perf_counter()

            if cfg.mirror:
                frame_bgr = cv2.flip(frame_bgr, 1)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # MediaPipe VIDEO mode requires monotonically increasing timestamps.
            timestamp_ms = int((time.perf_counter() - start) * 1000)
            t_stage = time.perf_counter()
            observations = landmarker.detect(frame_rgb, timestamp_ms)
            stage_totals["landmark"] += time.perf_counter() - t_stage

            t_stage = time.perf_counter()
            visible = tracker.update(observations)
            if visible:
                probs = classifier.predict(frame_rgb, [t.bbox for t in visible])
                for track, p in zip(visible, probs):
                    tracker.observe_probs(track, p)
            stage_totals["emotion"] += time.perf_counter() - t_stage

            frame_times.append(time.perf_counter() - t0)
            fps = 1.0 / (sum(frame_times) / len(frame_times)) if frame_times else 0.0

            t_stage = time.perf_counter()
            render(frame_bgr, visible, classifier.labels, mesh_style,
                   show_scores, cfg.show_fps, fps)
            stage_totals["render"] += time.perf_counter() - t_stage

            frame_index += 1

            if headless:
                if frame_index >= cfg.benchmark:
                    break
                continue

            cv2.imshow(cfg.window_name, frame_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                order = ["contours", "points", "none"]
                mesh_style = order[(order.index(mesh_style) + 1) % len(order)]
                logger.info("Mesh style -> %s", mesh_style)
            if key == ord("s"):
                show_scores = not show_scores
                logger.info("Score bars -> %s", show_scores)
    except KeyboardInterrupt:
        logger.info("Interrupted.")
    finally:
        cap.release()
        landmarker.close()
        if not headless:
            cv2.destroyAllWindows()
        elapsed = time.perf_counter() - start
        if frame_index:
            logger.info("Processed %d frames in %.1fs (%.1f FPS average)",
                        frame_index, elapsed, frame_index / elapsed)
            for stage, total in stage_totals.items():
                logger.info("  %-9s %6.1f ms/frame", stage,
                            total / frame_index * 1000)
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(config_from_args(argv))


if __name__ == "__main__":
    sys.exit(main())
