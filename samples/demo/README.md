# Demo media — procedurally generated, not captured

Nothing in this folder is a real recording, and none of it is a real deepfake.
These files exist so that `cli.py audio`, `cli.py video` and `cli.py text`
(and the corresponding web-UI paths) have something to run against. Four are
shipped (two `.txt`, two `.wav`); the two `.mp4` clips are git-ignored and must be
generated.

Regenerate all six with a still image of your own (the script stops without one):

```bash
python3 -m scripts.make_demo_media --still /path/to/photo.jpg
```

This overwrites the four shipped files.

| File | What it is |
|---|---|
| `pseudo-human.txt` | A 3-sentence passage from the human prose corpus in `text_selfsup`, after `benign_edit`. |
| `pseudo-ai.txt` | The **same passage** through `inject_boilerplate` then `lexical_smoothing`, then the same benign edit. Not output from any language model. |
| `pseudo-real-voice.wav` | 4 s of procedural formant speech from `audio_selfsup.synth_utterance`, then `benign_augment` (mild gain, a little noise, a resample round-trip) — the "camera-honest" edit. |
| `pseudo-fake-voice.wav` | The **same utterance**, put through `griffin_lim_phase` then `band_limit`, then the same benign edit. |
| `pseudo-real-clip.mp4` (not shipped, generate locally) | 48 frames (12 fps) of a Ken-Burns pan over a still you supply, each frame `benign_augment`-ed, muxed with `pseudo-real-voice.wav`. |
| `pseudo-fake-clip.mp4` (not shipped, generate locally) | The same pan with `selfsup.make_pseudo_fake` applied per frame (one or two of: upsample fingerprint, self-blend, double JPEG, spectral injection, diffusion smoothing, picked at random), then `benign_augment`, muxed with `pseudo-fake-voice.wav`. |

## Why these artefact chains, and not random ones

`make_demo_media.TEXT_ARTIFACTS` pins the text fake to `inject_boilerplate →
lexical_smoothing`: boilerplate connectives ("Notably, ... Additionally, ...
Overall, ...") plus lexical flattening are meant to imitate common LLM
habits, and together they produce prose that reads like an assistant. A
random draw can land on `inject_repetition`, whose output ("the wavefront that
the wavefront that") is trivially detectable but representative of nothing.

`make_demo_media.VOICE_ARTIFACTS` pins the audio fake to
`griffin_lim_phase → band_limit`: magnitude-only re-synthesis followed by a
high-frequency roll-off, chosen to imitate traces of neural vocoders. A random draw
from `audio_selfsup._FAKE_TRANSFORMS` can land on `noise_gate` alone, and the
shipped `audio.joblib` scores such a version of a demo utterance at about
**P(synthetic) = 0.28**, i.e. it misses it. That is a real gap, worth stating
rather than hiding behind a lucky seed.

## What these clips do and do not demonstrate

They demonstrate that each track runs end to end, that the signals move in the
expected direction, and what the per-frame timeline and the abstention band look
like on screen.

They do **not** demonstrate detection accuracy on real deepfakes: the fakes are
made with the same kind of transforms the models were trained on. `evaluate.py`
(leave-source-out cross-validation) does not show that either. The only tests on
outside data are the external image set, where the image model did worse than
chance, and HC3 for text. See [Results](../../README.md#results) in the top-level
README.
