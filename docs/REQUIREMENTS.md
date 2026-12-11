# Requirements

These requirements are written from the code as it stands.

## Purpose

Estimate whether an image, audio clip, text or video is synthetic, without any
hand-labelled deepfakes for training, and show the forensic measurements behind the
estimate. It is a research baseline, not a proof of authenticity: see the
[results](../README.md#results).

## Users

- A student or researcher studying forensic signals and label-free training.
- An analyst ranking a folder of unlabelled files to decide which to look at first,
  who must treat the ranking as a hint only.
- A developer calling the local JSON API.

## Functional requirements

| ID | The system shall | Where in the code |
|---|---|---|
| F1 | score a single image and give a verdict | `cli.py` (`image`), `pipeline.analyze_path` |
| F2 | score an audio file | `cli.py` (`audio`), `pipeline.analyze_audio_path`, `audio_io.py` |
| F3 | score text from a file or standard input | `cli.py` (`text`), `pipeline.analyze_text` |
| F4 | score a video from sampled frames and its audio track | `cli.py` (`analyze_video`), `app.py` (`analyze_video_file`) |
| F5 | report provenance and watermark markers in an image file | `watermark.inspect` |
| F6 | abstain near 0.5 for images, audio and text (not video) | `pipeline.is_inconclusive` |
| F7 | rank a folder of images and audio, with CSV output | `batch.py`, `cli.py` (`batch`) |
| F8 | draw maps showing where three image signals fired | `explain.py`, `cli.py --explain` |
| F9 | offer a web UI and JSON API | `app.py`, `templates/index.html` |
| F10 | train models from unlabelled or generated data | `train_selfsup.py`, `train_audio.py`, `train_text.py` |
| F11 | evaluate with grouped cross-validation and optional labelled sets | `evaluate.py`, `evaluate_audio.py`, `evaluate_text.py` |
| F12 | score each face in an image for forgery, separately from the verdict | `face.py`, `cli.py` (`face`) |

## Non-functional requirements

| ID | Requirement | How it is checked |
|---|---|---|
| N1 | Runs without a GPU, and uses an NVIDIA or Apple one if present | CI runs on CPU; `device.py` checks a GPU against the CPU. NVIDIA not yet run |
| N2 | The signal code needs only NumPy and Pillow | `.github/workflows/ci.yml` installs only those and pytest. A second step blocks the heavy packages outright |
| N3 | The same input gives the same score from any working directory | Paths resolve from the source tree (`paths.ROOT`). No test |
| N4 | `batch` and single-image analysis agree | `tests/test_batch.py` |
| N5 | Every file `batch` collects appears in its output, including unreadable ones | `tests/test_batch.py` |
| N6 | Signal primitives are correct and bounded | `tests/test_dsp.py` |
| N7 | Statistical watermark hints alone never override a verdict | `tests/test_watermark.py` |
| N8 | Uploads are limited to 100 MB and listed extensions | `app.py` (`MAX_BYTES`, `ALLOWED_EXTS`). No test |
| N9 | Shipped models load in a fresh install | `requirements.txt` pins scikit-learn 1.8.0; `tests/test_models.py` |
| N10 | Useful accuracy on real-world fakes | **Not met** for images (external AUC 0.329); not measured for audio or video |

## Environment

- Python 3.11 or newer for the shipped models.
- Packages in `requirements.txt`.
- `ffmpeg` for non-WAV audio, video audio tracks and demo clip muxing.
- Network access once, for about 45 MB of ResNet-18 weights; more for the optional
  corpus and dataset downloads.

## Out of scope

- Court-admissible or production authenticity decisions.
- Authentication, user accounts, rate limiting or safe exposure to the internet.
- Reading secret watermarks such as SynthID.
- Locating or identifying the generator that made a file.
- Real-time or streaming analysis.
