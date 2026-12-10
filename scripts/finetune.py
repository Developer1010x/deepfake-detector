"""Fine-tune a CNN real-vs-generated detector and evaluate it on ``benchmark.py``'s test set.

    python3 -m scripts.benchmark --download && python3 -m scripts.finetune

Where ``fusion.py`` learns from edits this project makes itself, this trains an
ImageNet ResNet-18 end to end on labelled generated images. Three choices matter:

  * Crops are taken from native pixels, never from a whole image resized to the
    network input: resizing averages away the traces being looked for.
  * Training crops are randomly rescaled and re-compressed. Without that a
    network can key on compression history and fail on any re-saved file;
    ``--no-augment`` measures how much this buys.
  * Epoch count and learning rate are fixed up front and the final epoch is
    always used, so the test set never selects a model.

Runs (each repeated over ``--seeds``): trained on all five generators, the same
without augmentation, and five more each leaving one generator out.
Writes ``benchmark/finetune.json`` and ``models/cnn.pt`` (a plain state dict,
loadable with ``weights_only=True``, so unlike a pickle it cannot run code).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from scripts import benchmark as b
from deepfake_detector.device import device

BATCH, EPOCHS, LR = 64, 5, 3e-4
N_FAKE = 2000   # generated images per run, split evenly, so every run trains on as many
WEIGHTS = b.ROOT / "models" / "cnn.pt"
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build(pretrained: bool) -> torch.nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18

    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    net.fc = torch.nn.Linear(net.fc.in_features, 1)
    return net


def to_tensor(imgs: list[np.ndarray]) -> torch.Tensor:
    """uint8 HWC images -> normalised NCHW float batch."""
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 255
    return (x - _MEAN) / _STD


def random_view(raw: bytes, rng: np.random.Generator, augment: bool) -> np.ndarray:
    """A random SIZE x SIZE training crop."""
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if augment and rng.random() < 0.5:
        s = max(rng.uniform(0.4, 1.0), b.SIZE / min(img.size))
        img = img.resize([max(b.SIZE, round(d * s)) for d in img.size], Image.LANCZOS)
    x, y = (int(rng.integers(0, d - b.SIZE + 1)) for d in img.size)
    img = img.crop((x, y, x + b.SIZE, y + b.SIZE))
    if augment and rng.random() < 0.5:
        img = b.jpeg(img, int(rng.integers(40, 96)))
    a = np.asarray(img)
    return a[:, ::-1] if rng.random() < 0.5 else a


def train(raw, cls, gens, seed: int, augment: bool) -> torch.nn.Module:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device()
    net = build(pretrained=True).to(dev)
    amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    fake = np.concatenate([rng.choice(np.flatnonzero(cls == g), N_FAKE // len(gens),
                                      replace=False) for g in gens])
    real = np.flatnonzero(cls == 0)
    steps = 2 * len(fake) // BATCH
    opt = torch.optim.AdamW(net.parameters(), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps * EPOCHS)
    lossf = torch.nn.BCEWithLogitsLoss()
    net.train()
    with ThreadPoolExecutor(8) as pool:
        for _ in range(EPOCHS):
            # Balanced: every fake once, reals drawn to match.
            order = rng.permutation(np.concatenate([fake, rng.choice(real, len(fake))]))
            for k in range(steps):
                idx = order[k * BATCH:(k + 1) * BATCH]
                seeds = rng.integers(0, 2**32, len(idx))
                views = list(pool.map(
                    lambda t: random_view(raw[t[0]], np.random.default_rng(t[1]), augment),
                    zip(idx, seeds)))
                y = torch.tensor(cls[idx] > 0, dtype=torch.float32, device=dev)
                opt.zero_grad()
                # bfloat16 on NVIDIA only: it needs no loss scaling there.
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    loss = lossf(net(to_tensor(views).to(dev)).squeeze(1), y)
                loss.backward()
                opt.step(); sched.step()
    return net.eval()


@torch.no_grad()
def predict(net, imgs: list[np.ndarray]) -> np.ndarray:
    """P(generated) for uint8 SIZE x SIZE images."""
    dev = next(net.parameters()).device
    out = [torch.sigmoid(net(to_tensor(imgs[i:i + BATCH]).to(dev)).squeeze(1)).cpu()
           for i in range(0, len(imgs), BATCH)]
    return torch.cat(out).numpy().astype(np.float64)


def views(raw, how="crop", corruption="none") -> list[np.ndarray]:
    return [np.asarray(b.CORRUPTIONS[corruption](
        b.normalise(Image.open(io.BytesIO(r)), how))) for r in raw]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    raw_tr, cls_tr, caps = b.read(b.TRAIN_FILES, args.n_train)
    raw_te, cls_te, _ = b.read(b.TEST_FILES, args.n_test, exclude=frozenset(caps))
    test = {c: views(raw_te, "crop", c) for c in b.CORRUPTIONS}
    test["resized"] = views(raw_te, "resize")
    gens = list(range(1, len(b.CLASSES)))
    res = {"epochs": EPOCHS, "lr": LR, "n_fake_per_run": N_FAKE, "n_train_raw": len(raw_tr), "seeds": []}
    for seed in range(args.seeds):
        out: dict = {"unseen": {}}
        for name, augment in (("augmented", True), ("no_augment", False)):
            t = time.time()
            net = train(raw_tr, cls_tr, gens, seed, augment)
            out[name] = {c: b.summarise(predict(net, v), cls_te) for c, v in test.items()}
            print(f"seed {seed} {name}: {time.time() - t:.0f}s",
                  {c: s["auc"][0] for c, s in out[name].items()})
            if seed == 0 and augment:
                WEIGHTS.parent.mkdir(exist_ok=True)
                torch.save({k: v.cpu() for k, v in net.state_dict().items()}, WEIGHTS)
        for g in gens:
            net = train(raw_tr, cls_tr, [k for k in gens if k != g], seed, True)
            p = predict(net, test["none"])
            out["unseen"][b.CLASSES[g]] = b.auc_ci(p[cls_te == 0], p[cls_te == g])
            print(f"seed {seed} unseen {b.CLASSES[g]}: {out['unseen'][b.CLASSES[g]]}")
        res["seeds"].append(out)
        b.OUT.mkdir(exist_ok=True)
        (b.OUT / "finetune.json").write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
