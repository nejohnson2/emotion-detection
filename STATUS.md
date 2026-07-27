# STATUS

_Last updated: 2026-07-27_

## State: working demo, not yet run in front of a live audience

The kiosk pipeline is complete and verified end to end. `make run` launches it.
Nothing is trained — both models are pretrained and downloaded.

## Completed

- **Pipeline**: MediaPipe Face Landmarker (VIDEO mode, N faces) → IoU tracker →
  batched HSEmotion ONNX classifier → EMA + dwell smoothing → OpenCV overlay.
- **Multi-face**: independent track IDs, per-person smoothing state, all faces
  classified in a single batched ONNX call.
- **Class suppression**: Contempt masked by default (it outbids Happiness on
  closed-mouth smiles); `--all-classes` restores raw output.
- **Self-test** (`make test`): 24 checks, no camera required; `--image` flag
  validates the real-face path and writes an annotated frame.
- **Benchmark mode** (`--benchmark N`): headless timing run for validating on a
  machine with no display.
- **Docs**: README covers setup, flags, measured performance, dependency
  quirks, and limitations.

## Verified

- Self-test: 24/24 pass, on macOS / Apple Silicon / Python 3.12.
- Real photo through the full pipeline → `Happiness 87%` → displays `SMILE`.
- Live camera, 1280×720, one face: **28.5 FPS**, ~12 ms/frame compute
  (landmark 5.4 / emotion 5.2 / render 1.1). Camera-bound, not compute-bound.
- Face-mesh contours render correctly (verified visually on an annotated frame).
- `pyflakes` clean.

## Not yet done

- **Never run with the GUI window open.** The `cv2.imshow` path is unexercised —
  everything was validated headless. Run `make run` locally and confirm the
  window, keyboard shortcuts (`q`/`m`/`s`), and mirror behaviour.
- **Never tested with 2+ real faces simultaneously.** Tracker identity logic is
  unit-tested with synthetic boxes only.
- **Not tested on Linux.** Deps are CPU/ONNX-only so it should port cleanly, but
  it is unconfirmed. `--benchmark` exists for exactly this check over SSH.
- No per-person neutral-expression calibration.
- Not run on the target kiosk display; label/chip sizing may need tuning for
  viewing distance.

## Known issues

- `hsemotion-onnx==0.3.1` cannot download its own weights (bare `import urllib`
  then calls `urllib.request`). Worked around by pre-seeding `~/.hsemotion/` in
  `scripts/download_models.py`. Re-check if the pin ever moves.
- `mediapipe==0.10.35` dropped `mp.solutions` entirely, so `drawing_utils` and
  the `FACEMESH_*` connection sets are gone. Contour indices are embedded in
  `emotion_detector/mesh_topology.py`. Most MediaPipe tutorials online will not
  run against this version.
- Face crops clamp to the frame, so faces at the very edge become non-square and
  predict slightly worse.
- AffectNet's rare classes (Contempt, Disgust, Fear) are noisy. Happiness,
  Neutral, and Surprise are the dependable ones.

## Possible next steps

- Per-track neutral calibration on first appearance (subtract resting baseline).
- Swap the IoU tracker for landmark-embedding matching if ID swaps show up with
  crowds.
- If this ever becomes research rather than demo: the 52 MediaPipe blendshapes
  (`output_face_blendshapes=True`, currently disabled in `faces.py`) are a much
  better feature vector than raw landmarks for training a small classifier —
  already normalised for head pose, scale, and identity.
