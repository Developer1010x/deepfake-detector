"""Measure the face-forgery model on labelled faces it was not trained on.

    python3 -m scripts.evaluate_face      # downloads about 100 MB once

The test split of JamieWithofs/Deepfake-and-real-images holds face crops, real and
forged. Its forgeries are not Face2Face reenactments, the kind the model was trained
on, so this measures how far the model carries over. Writes ``benchmark/face.json``.
"""

from __future__ import annotations

import io
import json
import sys

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from deepfake_detector.image import face
from deepfake_detector.paths import ROOT
from scripts.benchmark import OUT, auc_ci
from scripts.prepare_datasets import download

REPO = "JamieWithofs/Deepfake-and-real-images"
REVISION = "6a492449fba897ccf8460731d618dded5b5e9c4d"
FILE = ROOT / "datasets" / "faces" / "test.parquet"
N = 1000
FAKE, REAL = 0, 1


def main() -> int:
    url = (f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data/"
           "test-00000-of-00001.parquet")
    if not download(url, FILE):
        return 1
    table = pq.read_table(FILE)
    labels = np.array(table["label"])
    rng = np.random.default_rng(0)
    p = {}
    for lab in (REAL, FAKE):
        rows = np.sort(rng.choice(np.flatnonzero(labels == lab), N, replace=False))
        imgs = [Image.open(io.BytesIO(r["image"]["bytes"])) for r in table.take(rows).to_pylist()]
        p[lab] = np.concatenate([face.score(imgs[i:i + 64]) for i in range(0, N, 64)])
    res = {"dataset": REPO, "revision": REVISION, "n_per_class": N,
           "auc": auc_ci(p[REAL], p[FAKE]),
           "false_alarms_at_0.5": float((p[REAL] > 0.5).mean()),
           "detected_at_0.5": float((p[FAKE] > 0.5).mean())}
    OUT.mkdir(exist_ok=True)
    (OUT / "face.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
