# Deepfake Detector

[![CI](https://github.com/Developer1010x/deepfake-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Developer1010x/deepfake-detector/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F)](LICENSE) ![Python: NumPy DSP](https://img.shields.io/badge/Python-NumPy_DSP-3776AB?logo=python&logoColor=white) ![Runs on: CPU only](https://img.shields.io/badge/Runs_on-CPU_only-555555) [![IEEE CSITSS 2026: accepted](https://img.shields.io/badge/IEEE_CSITSS_2026-accepted-00629B)](https://sprajwallnarayana.vercel.app/#research)

Label-free, CPU-only detection of synthetic media across four modalities: images,
audio (synthetic or cloned voice), text (LLM-generated) and video.

One method is instantiated per modality:

    unlabelled corpus -> benign pseudo-real + artifact-injected pseudo-fake
                      -> interpretable forensic bank
                      -> calibrated classifier, leave-source-out cross-validation

No labelled deepfakes are needed. The system manufactures its own supervision from
an unlabelled corpus, with the aim of targeting artefact families rather than one
generator's fingerprint. The hand-crafted signals are named, physically motivated
measurements that are shown beside each result. They only partly explain a verdict:
the image model also uses 64 principal components of frozen, ImageNet-pretrained
ResNet-18 features, which have no such names.

> **Do not rely on this to decide whether a real file is fake.** Most figures below
> measure how well the models separate edits that this code applied itself. The one
> committed external image test scored **0.329 AUC, worse than chance**. Audio has
> never been tested on recorded speech, and video has not been evaluated at all.
> See [Results](#results).

## Install

    python3 -m venv .venv && source .venv/bin/activate     # Python 3.11 or newer
    pip install -r requirements.txt
    # ffmpeg is needed for non-WAV audio, video audio tracks and muxing demo clips:
    #   sudo apt-get install ffmpeg

`requirements.txt` pins scikit-learn 1.8.0, which the shipped models were saved with.
Under 1.10.0 none of the three loads and the tool falls back, with an error message,
to the much weaker fixed-weight combiners. CI checks that the models load.

**Bare metal and GPUs.** `deploy/install.sh` does the above without containers, checks
the hardware and runs the tests; `--service` adds a systemd service on Linux. The
device is chosen automatically: NVIDIA CUDA, then Apple MPS, then CPU, or set
`DEEPFAKE_DEVICE`. `python3 device.py` checks a GPU against the CPU. Tested on an
Apple M4; the NVIDIA and systemd paths have not been run yet.

The first image analysis with the learned model downloads about 45 MB of ResNet-18
weights. With `DEEPFAKE_OFFLINE=1` and no cached weights, the fixed-weight
combiner is used instead.

## Use

    python3 cli.py image  samples/fake/alpha-dog.jpg
    python3 cli.py audio  samples/demo/pseudo-fake-voice.wav
    python3 cli.py text   samples/demo/pseudo-ai.txt
    python3 cli.py video  clip.mp4 --every 12
    python3 cli.py watermark samples/fake/alpha-dog.jpg

    python3 cli.py image samples/fake/cat-astronaut.jpeg --explain /tmp/maps
    python3 cli.py batch DIR --csv ranked.csv    # rank a folder of images and audio
    python3 app.py                               # web UI + JSON API on :5000

`clip.mp4` stands for a video of your own. The web app has no authentication, so
it listens on 127.0.0.1 unless `HOST` is set. Do not set `FLASK_DEBUG=1`
together with a non-loopback `HOST`: that exposes the interactive debugger.

## How it works

| Modality | Signals | Self-supervision | Eval |
|---|---|---|---|
| Image | `detector.py` (7 statistics), `patterns.py`, `deep_features.py`, fused by `fusion.py` | `selfsup.py`, 5 artefact families | `evaluate.py` |
| Audio | `audio_detect.py`, 8 voice-forensic signals | `audio_selfsup.py`: griffin-lim phase, mel over-smoothing, band-limit, harmonic comb, noise gate | `evaluate_audio.py` |
| Text | `text_detect.py`, 8 LLM signals | `text_selfsup.py`: flattened burstiness, injected repetition, injected boilerplate, lexical smoothing, regularised punctuation | `evaluate_text.py` |
| Video | per-frame image fusion + temporal instability + the separately scored audio track | inherited | none |

Each trained model has a card at `models/*.meta.json` recording what it was fitted
on, its sample counts and the library versions that pickled it. `pipeline` compares
those versions on load. A model that is present but cannot be loaded is reported with
the real exception by the image, audio and text commands, `batch` (image model only)
and the web app.

**Abstention is deliberate.** For single images, audio and text, and in `batch`, a
probability less than 0.12 from 0.5 is reported as
`inconclusive - insufficient evidence`. A provenance marker in a file's metadata
overrides this for images. Video verdicts, in both the CLI and the web app, never
abstain, and only the web app applies the provenance override to video.

## Results

| What was measured | AUC | Accuracy | What it means |
|---|---|---|---|
| Image, cross-validation on pseudo-samples | 0.864 | 0.797 | Self-applied edits on 128 px tiles of 160 photographs. Not the shipped model |
| Image, shipped model, 30 held-out photographs and 30 pseudo-fakes | 0.717 | 0.667 | 30% of real photographs called synthetic (`models/fusion.meta.json`) |
| Image, external labelled set, 300 real and 300 fake | **0.329** | **0.492** | 299 of the 300 real images called synthetic |
| Audio, cross-validation on pseudo-samples | 0.957 | 0.909 | 40 procedurally generated utterances. No recorded or cloned speech |
| Text, cross-validation on pseudo-samples | 0.760 | 0.724 | 20 paragraphs of seed prose |
| Text, HC3 human against ChatGPT, 300 each | 0.825 | 0.725 | 160 of the 300 human answers called AI-generated |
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

Full tables are in `paper/`:

- `paper/results.md`, `paper/results.json` — image
- `paper/results_audio.md`, `paper/results_audio.json` — audio
- `paper/results_text.md`, `paper/results_text.json` — text
- `paper/figures/` — ROC, PR, calibration, confusion, per-artefact

Regenerate (these **overwrite** `paper/`):

    python3 fetch_corpus.py --n 160       # downloads the photograph corpus
    python3 prepare_datasets.py           # downloads CIFAKE and HC3
    python3 evaluate.py --patch 128 --real datasets/cifake/real --fake datasets/cifake/fake
    python3 evaluate_audio.py
    python3 evaluate_text.py --real datasets/hc3/human --fake datasets/hc3/ai

The image command is inferred from the sample counts in `paper/results.json`. The
audio tables and the text cross-validation tables reproduce exactly with
scikit-learn 1.8.0; the image and HC3 figures have not been re-run for this README.

To retrain the shipped models (these overwrite `models/`):

    python3 train_selfsup.py --patch 0 --per-image 3    # after fetch_corpus.py
    python3 train_audio.py
    python3 train_text.py --per-source 8

## Sample media

`samples/fake/` and `samples/demo/` hold small stand-ins so every path can be run.
The audio, text and video demo assets are **generated, not captured**, and each is
labelled as a stand-in in `samples/demo/README.md`.

**No personal media is shipped in this repository.** The video demo is built from a
still you supply:

    python3 make_demo_media.py --still /path/to/photo.jpg

On the three images in `samples/fake/` the shipped model gives:
`alpha-dog.jpg` 0.709 (possibly AI-generated), `cat-astronaut.jpeg` 0.607
(inconclusive) and `portrait.jpeg` 0.316 (likely real, a miss).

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
- **HEIC/HEIF works only in the web app**; `cli.py` does not register the decoder.
- **Model files are Python pickles.** Loading one can run arbitrary code, so only use
  `models/*.joblib` files that you trust.

What this is: a readable baseline for studying forensic signals and label-free
training. What it is not: a production authenticity guarantee, or a court-admissible
verdict.

## Documentation

- [Requirements](docs/REQUIREMENTS.md)
- [Design](docs/DESIGN.md)

## Tests

    python3 -m pytest -q

Covers the DSP primitives, explanation maps, watermark scan, batch triage, model
loading, the web app defaults and the benchmark's metrics. With only NumPy, Pillow and
pytest installed, the model tests skip; set `REQUIRE_MODELS=1` to make them mandatory.

## Licence

MIT. See `LICENSE`.

---

Built by **S. Prajwall Narayana** · [Portfolio](https://sprajwallnarayana.vercel.app) · [GitHub](https://github.com/Developer1010x)
