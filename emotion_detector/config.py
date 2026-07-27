"""Configuration for the emotion detector demo.

Every tunable lives here so the kiosk can be adjusted without touching logic.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LANDMARKER = REPO_ROOT / "models" / "face_landmarker.task"

# HSEmotion class names -> what we actually paint on the screen. The raw
# AffectNet labels read like a psychology paper; a kiosk wants plain words.
DISPLAY_NAMES = {
    "Anger": "ANGRY",
    "Contempt": "SMIRK",
    "Disgust": "DISGUST",
    "Fear": "AFRAID",
    "Happiness": "SMILE",
    "Neutral": "NEUTRAL",
    "Sadness": "FROWN",
    "Surprise": "SURPRISED",
}

# BGR, chosen to stay legible on a webcam feed.
EMOTION_COLORS = {
    "Anger": (60, 60, 235),
    "Contempt": (170, 120, 230),
    "Disgust": (90, 175, 130),
    "Fear": (200, 130, 90),
    "Happiness": (70, 210, 245),
    "Neutral": (190, 190, 190),
    "Sadness": (215, 150, 70),
    "Surprise": (225, 105, 210),
}


@dataclass
class Config:
    # --- capture ---
    camera: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    mirror: bool = True  # selfie view; people expect their reflection

    # --- face landmarking ---
    landmarker_path: Path = DEFAULT_LANDMARKER
    max_faces: int = 5
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # --- emotion model ---
    emotion_model: str = "enet_b0_8_best_vgaf"
    crop_margin: float = 0.20  # expand the landmark bbox before cropping
    # Classes zeroed out before the argmax (probabilities are renormalised).
    # Contempt is AffectNet's weakest class and reliably outbids Happiness on
    # closed-mouth smiles, which is exactly the kiosk's headline interaction.
    # Pass --all-classes to keep the raw 8-way output.
    suppress_classes: tuple[str, ...] = ("Contempt",)

    # --- temporal smoothing ---
    # Per-track EMA over the 8-way softmax. Lower alpha = steadier but laggier.
    ema_alpha: float = 0.35
    # A new label must win the argmax this many consecutive frames to be shown.
    dwell_frames: int = 6
    # ...and clear this confidence, otherwise we keep showing the previous word.
    min_confidence: float = 0.40
    # Frames a track survives without a detection before it is dropped.
    max_missing_frames: int = 15
    # Minimum IoU for a detection to be matched to an existing track.
    min_track_iou: float = 0.30

    # --- rendering ---
    mesh_style: str = "contours"  # contours | points | none
    show_scores: bool = False
    show_fps: bool = True
    window_name: str = "Emotion Detector"

    # --- misc ---
    log_level: str = "INFO"
    # >0 runs N frames with no window and reports per-stage timings, so the
    # pipeline can be validated over SSH on a headless machine.
    benchmark: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["landmarker_path"] = str(self.landmarker_path)
        return d


def build_parser() -> argparse.ArgumentParser:
    d = Config()
    p = argparse.ArgumentParser(
        prog="emotion-detector",
        description="Real-time multi-face emotion detection (MediaPipe + HSEmotion).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    cap = p.add_argument_group("capture")
    cap.add_argument("--camera", type=int, default=d.camera, help="camera index")
    cap.add_argument("--frame-width", type=int, default=d.frame_width)
    cap.add_argument("--frame-height", type=int, default=d.frame_height)
    cap.add_argument("--no-mirror", dest="mirror", action="store_false",
                     help="disable selfie-view horizontal flip")

    face = p.add_argument_group("face landmarking")
    face.add_argument("--landmarker-path", type=Path, default=d.landmarker_path)
    face.add_argument("--max-faces", type=int, default=d.max_faces)

    emo = p.add_argument_group("emotion model")
    emo.add_argument("--emotion-model", default=d.emotion_model,
                     choices=["enet_b0_8_best_vgaf", "enet_b0_8_best_afew",
                              "enet_b2_8", "enet_b2_7"])
    emo.add_argument("--crop-margin", type=float, default=d.crop_margin)
    emo.add_argument("--suppress-classes", nargs="*", default=list(d.suppress_classes),
                     choices=sorted(DISPLAY_NAMES),
                     help="emotion classes to exclude from the displayed argmax")
    emo.add_argument("--all-classes", action="store_true",
                     help="keep every class, including Contempt")

    smooth = p.add_argument_group("temporal smoothing")
    smooth.add_argument("--ema-alpha", type=float, default=d.ema_alpha)
    smooth.add_argument("--dwell-frames", type=int, default=d.dwell_frames)
    smooth.add_argument("--min-confidence", type=float, default=d.min_confidence)

    rend = p.add_argument_group("rendering")
    rend.add_argument("--mesh-style", default=d.mesh_style,
                      choices=["contours", "points", "none"])
    rend.add_argument("--show-scores", action="store_true",
                      help="draw a per-emotion probability bar chart")
    rend.add_argument("--no-fps", dest="show_fps", action="store_false")

    p.add_argument("--log-level", default=d.log_level,
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--benchmark", type=int, default=d.benchmark, metavar="N",
                   help="run N frames headless (no window) and report timings")
    return p


def config_from_args(argv: list[str] | None = None) -> Config:
    args = build_parser().parse_args(argv)
    values = vars(args)
    values["suppress_classes"] = (
        () if values.pop("all_classes", False)
        else tuple(values.get("suppress_classes") or ())
    )
    known = {f for f in Config.__dataclass_fields__}
    return Config(**{k: v for k, v in values.items() if k in known})
