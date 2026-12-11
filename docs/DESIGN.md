# Design

## Flow

```mermaid
flowchart TD
    subgraph Training
        C[Unlabelled or generated corpus] --> S[Pseudo-real and pseudo-fake views]
        S --> F[Features]
        F --> M[("models/*.joblib and model cards")]
    end
    subgraph Inference
        U[CLI, web app or batch] --> P[pipeline.py]
        P --> B[Signal banks]
        B --> Q{Model loads?}
        M --> Q
        Q -- yes --> L[Learned probability]
        Q -- no --> W[Fixed-weight combiner]
        L --> V[Abstention band]
        W --> V
        V --> O[Verdict]
        H[watermark.py: provenance marker] -- overrides for images --> O
    end
```

Video follows its own path in `cli.py` and `app.py`: frames go through the image
pipeline, the audio track through the audio pipeline, and a rule combines them (a
visual mean above 0.5, a temporal standard deviation above 0.15 or an audio score
above 0.5 flags the clip). It does not abstain.

## Module responsibilities

| Module | Responsibility |
|---|---|
| `detector.py`, `patterns.py` | Seven image signals and three pattern checks |
| `deep_features.py` | Frozen ResNet-18 embeddings of the image and its spectrum |
| `face.py` | Face finding and a third-party face-forgery score, outside the verdict |
| `audio_detect.py`, `text_detect.py` | Eight signals each, and fixed-weight combiners |
| `selfsup.py`, `audio_selfsup.py`, `text_selfsup.py` | Build the pseudo-labelled training data |
| `fusion.py` | Image feature assembly, PCA, classifier and calibration |
| `train_*.py`, `evaluate*.py` | Fit models; measure them and write `paper/` |
| `pipeline.py` | Model loading, scoring, abstention and verdicts |
| `watermark.py` | Provenance metadata and circumstantial watermark hints |
| `explain.py` | Spatial heat-maps |
| `audio_io.py` | WAV reading and `ffmpeg` transcoding |
| `cli.py`, `app.py`, `batch.py` | Command line, web and folder triage front ends |
| `fetch_corpus.py`, `prepare_datasets.py`, `make_demo_media.py` | Download data and build demo files |

## Main decisions and trade-offs

| Decision | Benefit | Cost |
|---|---|---|
| Train on self-applied edits instead of labelled deepfakes | No labelled data needed | Learns those edits; transfer is unproven and failed on the external image set |
| Hand-written signals in NumPy | Readable, testable, few dependencies | Weak alone, especially under fixed weights |
| Add frozen ResNet-18 features to the image model | AUC 0.864 against 0.853 hand-crafted only, on pseudo-samples | Needs torch and a download; less explainable |
| Fall back to fixed weights when a model cannot load | The tool still answers | The answer is much weaker, so every fallback is reported |
| Abstain within 0.12 of 0.5 | Fewer forced calls | The margin is a fixed constant, not derived from an evaluation |
| Only decodable provenance overrides a verdict | Statistical hints cannot cause confident false positives | Metadata can be stripped or forged |
| Persist models with joblib | Simple | Pickles are tied to library versions and can run code when loaded |
