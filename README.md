# Deepfake Detector

[![CI](https://github.com/Developer1010x/deepfake-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Developer1010x/deepfake-detector/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F)](LICENSE) ![Python: NumPy DSP](https://img.shields.io/badge/Python-NumPy_DSP-3776AB?logo=python&logoColor=white) ![Runs on: CPU, NVIDIA or Apple GPU](https://img.shields.io/badge/Runs_on-CPU_%7C_NVIDIA_%7C_Apple-555555) [![IEEE CSITSS 2026: accepted](https://img.shields.io/badge/IEEE_CSITSS_2026-accepted-00629B)](https://sprajwallnarayana.vercel.app/#research)

**Is this image, voice clip, video or piece of text real, or was it made by a machine?**
This project estimates an answer, shows the measurements behind it, and says
"inconclusive" when the evidence is weak.

Its research question is narrower: **can a detector be trained without ever being shown a
labelled fake?** The answer so far is in [Results](#results), including where it fails.

![Where the signals fired on an AI-generated image](docs/screenshots/explanation_maps.png)
*An AI-generated picture and three of the forensic maps drawn for it. Bright areas are
where each signal found something unusual.*

> **Do not rely on this to decide whether a real file is fake.** On the one external
> image test so far the detector scored **0.329 AUC, worse than guessing**. Audio has never
> been tested on recorded speech, and video has not been evaluated.

**Contents:** [Quick start](#quick-start) · [Reading a result](#reading-a-result) ·
[How it works](#how-it-works) · [Results](#results) · [Limitations](#honest-limitations) ·
[Repository layout](#repository-layout) · [Deployment and GPUs](#deployment-and-gpus) ·
[Reproducing the results](#reproducing-the-results)

## Quick start

Needs Python 3.11 or newer. Run every command from the repository root.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 -m deepfake_detector image samples/fake/alpha-dog.jpg
python3 -m deepfake_detector.web.app          # web page at http://127.0.0.1:5000
```

The first image analysis downloads about 45 MB of network weights. `ffmpeg` is needed for
video sound and for audio that is not WAV.

| To check | Command (after `python3 -m deepfake_detector`) |
|---|---|
| An image | `image photo.jpg` |
| An image, saving heat maps | `image photo.jpg --explain maps/` |
| A voice recording | `audio clip.wav` |
| A video, every 12th frame | `video clip.mp4 --every 12` |
| Text, from a file or `-` for standard input | `text essay.txt` |
| Faces in an image, for forgery (experimental) | `face photo.jpg` |
| AI tags in a file's metadata | `watermark photo.jpg` |
| A folder of images and audio, ranked | `batch DIR --csv ranked.csv`, or `--json ranked.json` |

## Reading a result

```text
$ python3 -m deepfake_detector image samples/fake/alpha-dog.jpg
  fft        : 0.487
  ela        : 0.774
  benford    : 0.054
  cfa        : 0.914        <- strongest: no trace of a camera's colour filter
  ...
  FUSION P(synthetic): 0.709  [fusion/gboost model]
  watermark  : 0.150  -> no watermark detected
  => possibly AI-generated  (confidence: medium)
```

- **The signals** at the top are individual measurements from 0 to 1, where higher looks
  more synthetic. No single one is reliable.
- **`P(synthetic)`** is the trained model's estimate after weighing everything. It is
  calibrated only on this project's own training edits, so read it as a score, not as a
  real-world probability.
- **The verdict** turns that score into words:

| Score | Verdict for an image |
|---|---|
| 0.38 or less | likely real |
| between 0.38 and 0.62 | inconclusive |
| 0.62 to 0.80 | possibly AI-generated |
| 0.80 or more | likely AI-generated |

A generator's name written in the file's own metadata overrides the score for images.
Video verdicts never come out inconclusive.

## How it works

### The idea: learn from damage, not from fakes

Normally a detector is trained on thousands of known fakes. It then tends to recognise
those particular generators and miss the next one. This project collects only ordinary
material and makes both halves of the training set itself:

```mermaid
flowchart LR
    A[Ordinary photos,<br/>no labels] --> B["Harmless edits<br/>(crop, brightness, save)"]
    A --> C["Edits imitating a generator<br/>(upscaling, smoothing, blending)"]
    B -->|labelled real| D[Measure<br/>forensic signals]
    C -->|labelled fake| D
    D --> E[Train a<br/>classifier]
    E --> F[Score a<br/>new file]
```

The bet is that a model which spots those traces will spot real generators too, because
they leave similar ones. This is called **self-supervision**. Whether the bet pays off is
an empirical question, and for images the evidence so far says **it does not**.

### What it looks for in an image

A camera leaves physical traces that a generator has no reason to reproduce:

| Signal | The question it asks |
|---|---|
| `fft` | Does fine detail fade with frequency as in a photo, or has upscaling distorted it? |
| `cfa` | Is there a trace of the colour filter in front of a camera sensor? |
| `noise` | Do neighbouring pixels' noise values follow each other suspiciously closely? |
| `wavelet` | Do edges and flat areas mix in natural proportions? |
| `ela`, `jpeg_ghost` | Were parts of the picture compressed differently from the rest? |
| `benford` | Do the digits in the compression data follow the pattern natural data does? |

Three pattern checks look for repeated spectral peaks, inconsistent regions and unusual
texture. The image model combines all of these with 64 features from a pretrained
**ResNet-18** network. Those are not human-readable, so the named signals explain a verdict
only in part.

### The other media

| Media | What is measured | Imitation edits used for training |
|---|---|---|
| **Voice** | 8 signals, including pitch and loudness that are too steady, missing high frequencies and unnaturally clean pauses | Phase reconstruction, over-smoothing, band-limiting, harmonic comb, noise gate |
| **Text** | 8 signals, including sentences of similar length, repeated phrases, narrow vocabulary and stock connectives | Evened-out sentences, repetition, boilerplate, simpler words, regular punctuation |
| **Video** | Each frame scored as an image, how much that score jumps around, and the sound track | None of its own |

**Faces (experimental).** The `face` command finds each face and scores it with
MesoInception-4, a published network trained in 2018 to spot Face2Face expression swaps.
It comes from [MesoNet](https://github.com/DariusAf/MesoNet) and was not trained here, so
it never changes the main verdict.

Every signal is written from scratch in NumPy (text uses only the standard library), and
the image and audio maths has property tests in `tests/test_dsp.py`.

## Results

**AUC** is the chance that a random fake scores higher than a random real file: 1.0 is
perfect, 0.5 is guessing, below 0.5 is backwards.

| What was measured | AUC | Accuracy | What it means |
|---|---|---|---|
| Image, cross-validation on pseudo-samples | 0.864 | 0.797 | Self-applied edits on 128 px tiles of 160 photographs. Not the shipped model |
| Image, shipped model, 30 held-out photographs and 30 pseudo-fakes | 0.717 | 0.667 | 30% of real photographs called synthetic (`models/fusion.meta.json`) |
| Image, external labelled set, 300 real and 300 fake | **0.329** | **0.492** | 299 of the 300 real images called synthetic |
| Audio, cross-validation on pseudo-samples | 0.957 | 0.909 | 40 procedurally generated utterances. No recorded or cloned speech |
| Text, cross-validation on pseudo-samples | 0.760 | 0.724 | 20 paragraphs of seed prose |
| Text, HC3 human against ChatGPT, 300 each | 0.825 | 0.725 | 160 of the 300 human answers called AI-generated |
| Faces, 1,000 real and 1,000 forged | 0.556 | 0.537 | Barely above guessing on forgeries unlike its training data (`benchmark/face.json`) |
| Video | not evaluated | not evaluated | |

Accuracy is at a threshold of 0.5, without abstention. How to read these:

- **The cross-validation figures are not deepfake detection rates.** The "fakes" are
  made by the same transforms the model learns from.
- **Image and text folds are not fully independent.** Folds are grouped by image tile
  and by two-sentence window, so tiles of one photograph, or windows of one
  paragraph, can be in both training and test. These figures are probably optimistic.
- **The external image result is a failure to transfer.** The result file does not
  name the test set; its size matches the CIFAKE default of `prepare_datasets.py`.
  The model tested was refitted on the tiles, so it is not the shipped one.
- **The HC3 model was also refitted by the evaluation script** and is not the shipped
  `text.joblib`. The fixed-weight combiner ranked HC3 better (AUC 0.960) but found
  only 25% of the AI answers at 0.5.
- **Some edits are largely missed.** Recall is 0.43 for double JPEG (image) and
  0.45 to 0.48 for three of the five text edits.
- **The fixed-weight fallbacks are weak.** On the pseudo-samples their AUC is 0.457
  (image), 0.455 (audio) and 0.663 (text), so the image and audio ones are below chance.

Full tables and figures are in [`paper/`](paper/). A benchmark against Stable Diffusion,
SDXL, DALL-E 3 and Midjourney images is in [`scripts/benchmark.py`](scripts/benchmark.py),
with a supervised CNN to compare against in [`scripts/finetune.py`](scripts/finetune.py).
Neither has published results yet.

## Honest limitations

- **Generalisation to real generators is unproven**, and the external image test
  above points against it. `samples/fake/portrait.jpeg` is a known miss, kept in the
  repository rather than quietly removed.
- **Small images lose information.** At 32x32, the size of CIFAKE, the block
  heterogeneity check cannot be computed at all.
- **Re-encoding and post-processing** (screenshots, messaging apps, noise, low-pass,
  JPEG) are likely to weaken the signals. Robustness to them has not been measured.
- **The audio corpus is procedural for both classes.** `models/audio.joblib` has never
  heard a human voice. A demo utterance altered by `noise_gate` alone scores about
  0.28, so it is missed.
- **Probabilities are calibrated on pseudo-samples only**, not on real-world data.
  Validate on a labelled benchmark before trusting this anywhere that matters.
- **Video accuracy has not been evaluated at all.**
- **HEIC/HEIF works only in the web app**; the command line does not register the decoder.
- **Model files are Python pickles.** Loading one can run arbitrary code, so only use
  `models/*.joblib` files that you trust.

## Repository layout

```text
deepfake_detector/        the detector itself
├── cli.py                command line
├── pipeline.py           loads models, scores a file, decides the verdict
├── batch.py              ranks a folder
├── watermark.py          reads AI tags and metadata
├── device.py             picks NVIDIA, Apple or CPU
├── image/                signals, heat maps, ResNet features, fusion model, faces
├── audio/                voice signals and audio loading
├── text/                 writing-style signals
└── web/                  web page and JSON API
scripts/                  everything run by hand
├── fetch_*, prepare_*    download data
├── train_*, finetune     train models
└── evaluate*, benchmark  measure them
models/                   trained models, each with a card saying how it was made
paper/                    committed results and figures
samples/                  small files to try; none contains personal media
tests/                    automated tests
deploy/                   bare-metal install and systemd service
docs/                     design and requirements
```

More detail: [design and trade-offs](docs/DESIGN.md) · [requirements](docs/REQUIREMENTS.md) ·
[sample files](samples/demo/README.md)

## Deployment and GPUs

No containers are needed:

```bash
deploy/install.sh             # environment, hardware check, tests
deploy/install.sh --service   # also a systemd service (Linux)
```

The device is chosen automatically: NVIDIA (CUDA), then Apple (MPS), then CPU. Set
`DEEPFAKE_DEVICE=cuda:0` or `cpu` to choose. `python3 -m deepfake_detector.device` checks
that a GPU gives the same answers as the CPU.

Tested on an Apple M4. **The NVIDIA and systemd paths have not been run yet.**

The web app has **no login**, so it accepts connections only from the same machine unless
`HOST` is set. Put an authenticating proxy in front before exposing it, and never combine
`FLASK_DEBUG=1` with a public `HOST`: that exposes an interactive debugger. `/healthz`
returns an error if any model fails to load.

`requirements.txt` pins scikit-learn 1.8.0 because the saved models do not load under
1.10.0. Without a model the tool falls back, with an error message, to a much weaker fixed
formula. `DEEPFAKE_OFFLINE=1` prevents the weight download, with the same effect on images
if the weights are not already cached.

## Reproducing the results

These **overwrite** files in `paper/`:

```bash
python3 -m scripts.fetch_corpus --n 160       # photographs
python3 -m scripts.prepare_datasets           # CIFAKE and HC3
python3 -m scripts.evaluate --patch 128 --real datasets/cifake/real --fake datasets/cifake/fake
python3 -m scripts.evaluate_audio
python3 -m scripts.evaluate_text --real datasets/hc3/human --fake datasets/hc3/ai
```

The image command is inferred from the sample counts in `paper/results.json`. The audio
tables and the text cross-validation tables reproduce exactly with scikit-learn 1.8.0; the
image and HC3 figures have not been re-run.

These **overwrite** the trained models:

```bash
python3 -m scripts.train_selfsup --patch 0 --per-image 3    # after fetch_corpus
python3 -m scripts.train_audio
python3 -m scripts.train_text --per-source 8
```

The real-generator benchmark writes only to `benchmark/`:

```bash
python3 -m scripts.benchmark --download       # about 1.1 GB
python3 -m scripts.benchmark
```

Tests: `python3 -m pytest`. With only NumPy, Pillow and pytest installed the model tests are
skipped; `REQUIRE_MODELS=1` makes them mandatory, as in CI.

## Licence

MIT. See `LICENSE`. Two bundled models are other people's work under their own licences:
MesoInception-4 (Apache-2.0) and the YuNet face finder (MIT). See `models/licenses/`.

---

Built by **S. Prajwall Narayana** · [Portfolio](https://sprajwallnarayana.vercel.app) · [GitHub](https://github.com/Developer1010x)
