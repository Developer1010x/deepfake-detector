"""Benchmark the image detector on real photographs against five real generators.

    python3 -m scripts.benchmark --download     # about 1.1 GB, once
    python3 -m scripts.benchmark

The label-free figures in ``paper/`` measure recovery of edits this project
applied itself. This script measures the thing that matters: real photographs
(MS COCO) against SD 2.1, SDXL, SD 3, DALL-E 3 and Midjourney v6, using the
public Defactify dataset pinned to one revision.

What it compares, all on the same test images:

  label-free (shipped)  models/fusion.joblib, never shown a generated image
  supervised            the same features and classifier, fitted on labels. Its
                        training photographs, image size and sample count differ
                        from the shipped model's too, not only the supervision
  linear probe          logistic regression on the same features
  trivial control       logistic regression on mean gradient and JPEG size only.
                        Anything the models score must be read against this: it
                        is how much of the task needs no forensics at all.

Guards against a flattering number:

  * In the raw files image SIZE gives the label away (DALL-E 3 is always about
    270 px, SDXL 1024 px), so everything becomes 256x256 first: by native-pixel
    centre crop (primary) and, as a check, by resizing the centre square.
  * Test images come from the dataset's validation split, and any whose caption
    also occurs in the training images is dropped.
  * "Unseen generator" figures train with that generator left out entirely.
  * AUCs carry stratified bootstrap 95% confidence intervals.

Writes ``benchmark/``. Never touches ``paper/`` or ``models/``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from deepfake_detector.paths import ROOT

DATA = ROOT / "datasets" / "defactify"
OUT = ROOT / "benchmark"

REPO = "Rajarshi-Roy-research/Defactify_Image_Dataset"
REVISION = "1c3b714c9691eb6dd11c2c1e92eab1ac29584fa0"
TRAIN_FILES = ("train-00000-of-00007.parquet",)
TEST_FILES = ("validation-00000-of-00002.parquet", "validation-00001-of-00002.parquet")
CLASSES = ("real", "SD 2.1", "SDXL", "SD 3", "DALL-E 3", "Midjourney v6")
SIZE = 256


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #


def normalise(img: Image.Image, how: str) -> Image.Image:
    """Any image -> SIZE x SIZE RGB, so that dimensions carry no information."""
    img = img.convert("RGB")
    w, h = img.size
    side = SIZE if how == "crop" else min(w, h)
    if min(w, h) < side:
        raise ValueError(f"image {w}x{h} is smaller than {side}px")
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    return img if side == SIZE else img.resize((SIZE, SIZE), Image.LANCZOS)


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def half_res(img: Image.Image) -> Image.Image:
    return img.resize((SIZE // 2, SIZE // 2), Image.LANCZOS).resize((SIZE, SIZE), Image.BICUBIC)


CORRUPTIONS = {"none": lambda im: im, "JPEG q70": lambda im: jpeg(im, 70),
               "JPEG q50": lambda im: jpeg(im, 50), "half resolution": half_res}


def read(files: tuple[str, ...], per_class: int, exclude: frozenset[str] = frozenset()):
    """First ``per_class`` usable rows of each class: (jpeg bytes, class ids, captions)."""
    import pyarrow.parquet as pq

    raw, cls, caps = [], [], []
    count = [0] * len(CLASSES)
    for name in files:
        for batch in pq.ParquetFile(DATA / name).iter_batches(batch_size=256):
            for row in batch.to_pylist():
                k = int(row["Label_B"])
                if count[k] >= per_class or row["Caption"] in exclude:
                    continue
                data = row["Image"]["bytes"]
                if min(Image.open(io.BytesIO(data)).size) < SIZE:
                    continue
                raw.append(data); cls.append(k); caps.append(row["Caption"])
                count[k] += 1
    print(f"  {', '.join(f'{c} {n}' for c, n in zip(CLASSES, count))}")
    return raw, np.array(cls), caps


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #


def trivial_features(img: Image.Image) -> np.ndarray:
    g = np.asarray(img.convert("L"), dtype=np.float32)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return np.array([np.abs(np.diff(g, axis=0)).mean(), np.abs(np.diff(g, axis=1)).mean(),
                     g.mean(), g.std(), buf.tell()])


def features(raw: list[bytes], how: str, corruption: str = "none") -> dict[str, np.ndarray]:
    """Hand-crafted, deep and trivial features, cached by content."""
    from deepfake_detector.image.fusion import deep_matrix, handcrafted_matrix

    key = hashlib.sha256(f"{how}|{corruption}|{SIZE}|v1".encode())
    for r in raw:
        key.update(hashlib.sha256(r).digest())
    cache = DATA / "cache" / f"{key.hexdigest()[:20]}.npz"
    if cache.exists():
        return dict(np.load(cache))
    print(f"  extracting features: {len(raw)} images, {how}, {corruption}")
    parts: dict[str, list] = {"hand": [], "deep": [], "trivial": []}
    for i in range(0, len(raw), 256):
        imgs = [CORRUPTIONS[corruption](normalise(Image.open(io.BytesIO(r)), how))
                for r in raw[i:i + 256]]
        parts["hand"].append(handcrafted_matrix(imgs))
        parts["deep"].append(deep_matrix(imgs))
        parts["trivial"].append(np.stack([trivial_features(im) for im in imgs]))
    out = {k: np.concatenate(v) for k, v in parts.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


# --------------------------------------------------------------------------- #
# models: each is fit(features, y) -> function from features to P(synthetic)
# --------------------------------------------------------------------------- #


def fit_fusion(F, y):
    from deepfake_detector.image.fusion import FusionModel

    m = FusionModel().fit(F["hand"], F["deep"], y)
    return lambda G: m.predict_proba(G["hand"], G["deep"])


def _fit_logreg(blocks):
    def fit(F, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        def stack(G):
            return np.concatenate([G[b] for b in blocks], axis=1)

        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))
        m.fit(stack(F), y)
        return lambda G: m.predict_proba(stack(G))[:, 1]
    return fit


SUPERVISED = {"supervised": fit_fusion,
              "linear probe": _fit_logreg(("hand", "deep")),
              "trivial control": _fit_logreg(("trivial",))}


def balanced_rows(cls: np.ndarray, gens: list[int], seed: int = 0) -> np.ndarray:
    """Training rows: equal real and fake, the fakes split evenly over ``gens``."""
    rng = np.random.default_rng(seed)
    real = np.flatnonzero(cls == 0)
    per = min([len(real) // len(gens)] + [int((cls == g).sum()) for g in gens])
    fake = [rng.choice(np.flatnonzero(cls == g), per, replace=False) for g in gens]
    return np.sort(np.concatenate([rng.choice(real, per * len(gens), replace=False), *fake]))


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    """P(a fake scores above a real), ties counted half."""
    r = np.sort(real)
    below = np.searchsorted(r, fake, "left")
    upto = np.searchsorted(r, fake, "right")
    return float((below + upto).mean() / (2 * len(r)))


def auc_ci(real, fake, n: int = 1000, seed: int = 0) -> list[float]:
    """[AUC, low, high]: stratified bootstrap 95% interval."""
    rng = np.random.default_rng(seed)
    boot = [auc(rng.choice(real, len(real)), rng.choice(fake, len(fake))) for _ in range(n)]
    return [round(v, 4) for v in (auc(real, fake), *np.percentile(boot, [2.5, 97.5]).tolist())]


def summarise(p: np.ndarray, cls: np.ndarray) -> dict:
    real, fake = p[cls == 0], p[cls > 0]
    strict = np.quantile(real, 0.95)
    return {"auc": auc_ci(real, fake),
            "per_generator": {CLASSES[g]: auc_ci(real, p[cls == g])
                              for g in range(1, len(CLASSES))},
            "tpr_at_5pct_fpr": round(float((fake > strict).mean()), 4),
            "fpr_at_0.5": round(float((real > 0.5).mean()), 4),
            "tpr_at_0.5": round(float((fake > 0.5).mean()), 4)}


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #


def _ci(v) -> str:
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def markdown(res: dict) -> str:
    L = ["# Benchmark: real photographs against five generators", "",
         f"Dataset: [{REPO}](https://huggingface.co/datasets/{REPO}) at `{REVISION[:8]}`. "
         f"Test: {res['n_test_real']} real and {res['n_test_fake']} generated images. "
         f"Training (supervised rows only): {res['n_train']} images. "
         "AUC with bootstrap 95% intervals; 0.5 is chance. Generated by `benchmark.py`.", ""]
    for how, title in (("crop", "Native-pixel 256 px crop (primary)"),
                       ("resize", "Centre square resized to 256 px (check)")):
        r = res[how]
        L += [f"## {title}", "",
              "| Model | AUC | Detected at 5% false alarms | False alarms at 0.5 | Detected at 0.5 |",
              "|---|---|---|---|---|"]
        for m, s in r["models"].items():
            L.append(f"| {m} | {_ci(s['auc'])} | {s['tpr_at_5pct_fpr']:.1%} | "
                     f"{s['fpr_at_0.5']:.1%} | {s['tpr_at_0.5']:.1%} |")
        L += ["", "AUC by generator. \"Unseen\" means that generator was left out of training.", "",
              "| Model | " + " | ".join(CLASSES[1:]) + " |", "|---" * len(CLASSES) + "|"]
        for m, s in r["models"].items():
            L.append(f"| {m} | " + " | ".join(
                f"{s['per_generator'][g][0]:.3f}" for g in CLASSES[1:]) + " |")
        for m, s in r["unseen"].items():
            L.append(f"| {m}, unseen | " + " | ".join(_ci(s[g]) for g in CLASSES[1:]) + " |")
        L.append("")
    L += ["## Robustness (crop; test images altered, models unchanged)", "",
          "| Model | " + " | ".join(res["robustness"]) + " |",
          "|---" * (len(res["robustness"]) + 1) + "|"]
    for m in next(iter(res["robustness"].values())):
        L.append(f"| {m} | " + " | ".join(f"{c[m][0]:.3f}" for c in res["robustness"].values()) + " |")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="fetch the dataset files, then exit")
    ap.add_argument("--n-train", type=int, default=1000, help="images per class (max)")
    ap.add_argument("--n-test", type=int, default=500, help="images per class (max)")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    if args.download:
        from scripts.prepare_datasets import download

        base = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data"
        return 0 if all([download(f"{base}/{f}", DATA / f)
                         for f in TRAIN_FILES + TEST_FILES]) else 1
    missing = [f for f in TRAIN_FILES + TEST_FILES if not (DATA / f).exists()]
    if missing:
        print(f"ERROR: missing {missing}; run with --download first", file=sys.stderr)
        return 1

    from deepfake_detector import pipeline

    shipped = pipeline.load_model()
    if shipped is None:
        print(f"ERROR: shipped model unusable: {pipeline.load_error()}", file=sys.stderr)
        return 1

    print("train:")
    raw_tr, cls_tr, caps_tr = read(TRAIN_FILES, args.n_train)
    print("test:")
    raw_te, cls_te, _ = read(TEST_FILES, args.n_test, exclude=frozenset(caps_tr))
    y_tr = (cls_tr > 0).astype(int)
    all_gens = list(range(1, len(CLASSES)))
    res = {"dataset": REPO, "revision": REVISION, "size": SIZE,
           "n_test_real": int((cls_te == 0).sum()), "n_test_fake": int((cls_te > 0).sum()),
           "n_train": int(len(balanced_rows(cls_tr, all_gens))),
           "env": pipeline.env_versions()}

    def label_free(G):
        return shipped.predict_proba(G["hand"], G["deep"])

    def rows(F, idx):
        return {k: v[idx] for k, v in F.items()}

    fitted = {}
    for how in ("crop", "resize"):
        Ftr, Fte = features(raw_tr, how), features(raw_te, how)
        idx = balanced_rows(cls_tr, all_gens)
        models = {"label-free (shipped)": label_free,
                  **{n: fit(rows(Ftr, idx), y_tr[idx]) for n, fit in SUPERVISED.items()}}
        fitted[how] = models
        unseen: dict[str, dict] = {n: {} for n in SUPERVISED}
        for g in all_gens:
            idx = balanced_rows(cls_tr, [k for k in all_gens if k != g])
            for n, fit in SUPERVISED.items():
                p = fit(rows(Ftr, idx), y_tr[idx])(Fte)
                unseen[n][CLASSES[g]] = auc_ci(p[cls_te == 0], p[cls_te == g])
        res[how] = {"models": {n: summarise(f(Fte), cls_te) for n, f in models.items()},
                    "unseen": unseen}

    res["robustness"] = {}
    for c in CORRUPTIONS:
        G = features(raw_te, "crop", c)
        res["robustness"][c] = {}
        for n, f in fitted["crop"].items():
            p = f(G)
            res["robustness"][c][n] = auc_ci(p[cls_te == 0], p[cls_te > 0])

    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    (OUT / "results.md").write_text(markdown(res))
    print(markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
