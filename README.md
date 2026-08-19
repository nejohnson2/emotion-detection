# Emotion Detector

A walk-up kiosk demo: point a webcam at a crowd, and each person gets a live
face-mesh overlay with their facial expression named above their head
(`SMILE`, `FROWN`, `SURPRISED`, ...). Multiple faces are tracked and labelled
independently.

This is the facial-expression counterpart to the MediaPipe hand-tracking ASL
demo — same interaction model, different modality. It is a **demo**, not a
research artifact: it uses pretrained models off the shelf and trains nothing.

## How it works

```
webcam frame (BGR)
  └─ mirror + convert to RGB
      ├─ MediaPipe Face Landmarker (VIDEO mode, up to N faces)
      │     → 478 landmarks/face → bounding box
      ├─ IoU tracker → stable per-person track IDs
      ├─ square, padded face crops (RGB) → batched in ONE ONNX call
      │     → HSEmotion EfficientNet-B0 (AffectNet) → 8-way softmax
      ├─ per-track EMA + dwell hysteresis → stable displayed label
      └─ OpenCV overlay: contours + label chip
```

Two models, both CPU-only, both downloaded by `make models`:

| Role | Weights file | Architecture | Trained on | Size |
|---|---|---|---|---|
| Landmarks | MediaPipe `face_landmarker.task` (float16) | BlazeFace + mesh regressor | Google's internal face corpus | 3.6 MB |
| Emotion | HSEmotion `enet_b0_8_best_vgaf` | EfficientNet-B0 | ImageNet → VGGFace2 → **AffectNet** | 15 MB |

### Reading the emotion model's name

`enet_b0_8_best_vgaf` describes the *checkpoint*, not the training data:

| Fragment | Meaning |
|---|---|
| `enet_b0` | EfficientNet-B0 architecture |
| `8` | 8 output classes |
| `best_vgaf` | the checkpoint that scored best on the VGAF benchmark |

**The `vgaf` suffix does not mean the model was trained on VGAF.** VGAF
("Video level Group AFfect") and AFEW ("Acted Facial Expression In The Wild")
are EmotiW *video* benchmarks used only to select among checkpoints. Training
was on **AffectNet** — ~291k web images hand-labelled with 8 emotion
categories ([Mollahosseini et al., 2017](https://arxiv.org/abs/1708.03985)).
The sibling `enet_b0_8_best_afew` is the same recipe with a different
checkpoint chosen; the two score 61.32% and 60.95% on AffectNet 8-class, which
is why they behave so similarly.

AffectNet's taxonomy is the sole reason the kiosk shows these eight particular
words — including Contempt, which is why it needs suppressing (see below).

Reported accuracy for `enet_b0_8_best_vgaf`: **61.32%** on AffectNet 8-class,
64.57% on 7-class. Competitive for this benchmark, but it means the model is
wrong on roughly two frames in five. Happiness and Neutral carry most of that
accuracy; the rare classes carry most of the error.

The emotion model runs on **ONNX Runtime CPU**, so the same code and the same
pinned dependencies run unchanged on Apple Silicon and on Linux — no CUDA, no
MPS, no per-machine build.

## Setup

Requires Python 3.11+ (verified on 3.12; MediaPipe has no 3.14 wheels yet).

```bash
make setup     # creates .venv, installs pinned deps
make models    # downloads both model files
make run       # launches the kiosk
```

Or manually:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_models.py
.venv/bin/python -m emotion_detector.app
```

On macOS the first run triggers a camera-permission prompt; grant it to your
terminal under **System Settings → Privacy & Security → Camera**.

## Usage

```bash
make run       # default kiosk
make demo      # no FPS overlay, up to 8 faces
make scores    # per-emotion probability bars (tuning/debugging)
make test      # headless self-test, no camera needed
```

Keys while running: `q`/`ESC` quit · `m` cycle mesh style · `s` toggle score bars.

Useful flags:

```bash
--camera 1                     # pick a different capture device
--max-faces 8                  # more simultaneous people
--mesh-style points|contours|none
--dwell-frames 10              # steadier labels, slower to react
--ema-alpha 0.2                # heavier smoothing
--min-confidence 0.5           # stay on "..." unless confident
--all-classes                  # re-enable Contempt (see below)
--benchmark 200                # headless timing run, no window
--no-mirror                    # disable selfie-view flip
```

## Emotion classes

The model emits 8 AffectNet classes, remapped to kiosk-friendly words in
[config.py](emotion_detector/config.py):

| Model class | Displayed |
|---|---|
| Happiness | SMILE |
| Sadness | FROWN |
| Surprise | SURPRISED |
| Anger | ANGRY |
| Fear | AFRAID |
| Disgust | DISGUST |
| Neutral | NEUTRAL |
| Contempt | SMIRK *(suppressed by default)* |

**Contempt is suppressed by default.** It is AffectNet's weakest and noisiest
class, and in practice it outbids Happiness on closed-mouth smiles — on a test
portrait the raw model returned `Contempt 62% / Happiness 33%` for an obvious
polite smile; with Contempt suppressed the same frame reads `Happiness 87%`.
Since "walk up and smile" is the whole point of the kiosk, the default is worth
it. Pass `--all-classes` for the unmodified 8-way output, or
`--suppress-classes Contempt Disgust` to mask others.

Suppression zeroes those entries and renormalises the softmax; it does not
retrain or recalibrate anything.

## Label stability

Raw per-frame predictions flicker hard enough to look broken. Two mechanisms
fix this, both in [tracking.py](emotion_detector/tracking.py):

- **EMA smoothing** (`--ema-alpha`, default 0.35) over each track's softmax.
- **Dwell hysteresis** (`--dwell-frames`, default 6): a challenging class must
  win the smoothed argmax for N consecutive frames *and* clear
  `--min-confidence` before the displayed word changes.

A track shows `...` until it has a confident label. Lower `--ema-alpha` and
raise `--dwell-frames` for a calmer display; do the reverse for snappier
reactions.

## Measured performance

MacBook (Apple Silicon), 1280×720, one face, CPU only:

| Stage | ms/frame |
|---|---|
| Face landmarking | 5.6 |
| Crop + emotion (batched) | 5.3 |
| Render | 1.1 |
| **End-to-end** | **27.2 FPS** (camera-bound) |

Compute is ~12 ms/frame, so the loop is limited by the 30 FPS camera, not the
models. Batching matters with a crowd: five faces cost ~23 ms in one ONNX call
versus ~39 ms one at a time.

## Self-test

`make test` runs without a camera and checks geometry helpers, tracker identity
under motion and occlusion, EMA/dwell behaviour (including that a 2-frame spike
does *not* flip the label), and a full frame round-trip.

To validate the real-face path end to end and write an annotated image:

```bash
.venv/bin/python scripts/selftest.py --image /path/to/photo.jpg
```

## Layout

```
emotion_detector/
  app.py            capture loop, CLI entry point
  config.py         all tunables + argparse
  faces.py          MediaPipe Face Landmarker wrapper, bbox maths
  emotion.py        HSEmotion ONNX wrapper, batched inference, class masking
  tracking.py       IoU tracker, EMA smoothing, dwell hysteresis
  render.py         OpenCV overlay
  mesh_topology.py  face-mesh contour indices (see below)
scripts/
  download_models.py
  selftest.py
```

## Notes on dependency quirks

Two upstream issues are worked around in this repo; both are worth knowing
before upgrading.

1. **`hsemotion-onnx==0.3.1` cannot download its own weights.** It calls
   `urllib.request.urlretrieve` after a bare `import urllib`, which always
   raises `AttributeError`. `scripts/download_models.py` pre-populates the
   `~/.hsemotion/` cache the library reads from, so its broken code path is
   never reached. [emotion.py](emotion_detector/emotion.py) raises a clear
   error if the cache is missing.

2. **`mediapipe==0.10.35` removed the legacy `mp.solutions` package**, taking
   `drawing_utils` and the `FACEMESH_*` connection sets with it — only the
   `tasks` API ships now. The face-mesh contour indices are therefore embedded
   in [mesh_topology.py](emotion_detector/mesh_topology.py) and rendering is
   done directly with OpenCV. Any tutorial code you find that imports
   `mp.solutions.face_mesh` will not run against this version.

Also note: HSEmotion's preprocessing applies ImageNet mean/std in **RGB**
channel order. Passing OpenCV's native BGR silently degrades predictions rather
than raising, so crops stay RGB from capture through to inference.

## Known limitations

- **AffectNet label noise.** The low-frequency classes (Contempt, Disgust,
  Fear) are unreliable in the wild. Happiness, Neutral, and Surprise are solid;
  treat the rest as approximate.
- **No per-person neutral calibration.** Resting faces differ, and some people
  read as mildly sad or angry at rest. A short per-track baseline subtraction
  would help and is not implemented.
- **Face crops are squared but clamped to the frame**, so faces at the very
  edge get a slightly non-square crop and correspondingly worse predictions.
- **Tracking is IoU-only.** Two people who cross paths closely can swap IDs,
  which swaps their smoothing state. Fine for a kiosk, not for analytics.
- Expression recognition reflects the biases of its training data and should
  not be used to make consequential judgements about people.
