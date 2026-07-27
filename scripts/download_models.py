#!/usr/bin/env python3
"""Fetch both model files.

The MediaPipe face landmarker goes to ./models/. The HSEmotion ONNX weights go
to ~/.hsemotion/ -- that path is hardcoded inside hsemotion-onnx, and its own
lazy downloader is broken in 0.3.1 (it calls urllib.request after a bare
`import urllib`), so we must populate that cache ourselves.
"""

from __future__ import annotations

import argparse
import logging
import sys
import urllib.request
from pathlib import Path

from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(message)s")
logger = logging.getLogger("download_models")

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
HSEMOTION_CACHE = Path.home() / ".hsemotion"

LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
EMOTION_URL = (
    "https://github.com/HSE-asavchenko/face-emotion-recognition/blob/main/"
    "models/affectnet_emotions/onnx/{name}.onnx?raw=true"
)


def download(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and not force:
        logger.info("Already present: %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
        return dest

    logger.info("Downloading %s -> %s", url, dest)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with tqdm(unit="B", unit_scale=True, unit_divisor=1024, desc=dest.name) as bar:
        def hook(block_num: int, block_size: int, total_size: int) -> None:
            if total_size > 0:
                bar.total = total_size
            bar.update(block_size)

        urllib.request.urlretrieve(url, tmp, reporthook=hook)

    size = tmp.stat().st_size
    if size < 100_000:  # a GitHub HTML error page rather than the weights
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"Download from {url} looks wrong ({size} bytes).")
    tmp.replace(dest)
    logger.info("Saved %s (%.1f MB)", dest, size / 1e6)
    return dest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--emotion-model", default="enet_b0_8_best_vgaf",
                   choices=["enet_b0_8_best_vgaf", "enet_b0_8_best_afew",
                            "enet_b2_8", "enet_b2_7"])
    p.add_argument("--force", action="store_true", help="re-download even if cached")
    args = p.parse_args()

    download(LANDMARKER_URL, MODELS_DIR / "face_landmarker.task", args.force)
    download(EMOTION_URL.format(name=args.emotion_model),
             HSEMOTION_CACHE / f"{args.emotion_model}.onnx", args.force)
    logger.info("All models ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
