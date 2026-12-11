"""Face-forgery scores from MesoInception-4 (Afchar et al., WIFS 2018).

The other image signals look for wholly generated pictures. This one looks at each
face for reenactment, where a real video's expression has been replaced. It is
reported beside the main verdict and never changes it: the published weights are
from 2018, and see the README for how they do on newer material.

The network is a PyTorch port of https://github.com/DariusAf/MesoNet (Apache-2.0),
``weights/MesoInception_F2F.h5``; ``models/mesoinception_f2f.meta.json`` records the
origin. Its output is P(real), so it is flipped here.
"""

from __future__ import annotations

import functools

import numpy as np
import torch
from PIL import Image
from torch import nn

from deepfake_detector.device import device
from deepfake_detector.paths import ROOT

WEIGHTS = ROOT / "models" / "mesoinception_f2f.pt"
DETECTOR = ROOT / "models" / "yunet.onnx"      # OpenCV Zoo face finder, MIT licence
MIN_CONFIDENCE = 0.8
SIZE = 256
MARGIN = 0.3        # context kept around a detected face, as a fraction of its size
MIN_FACE = 64       # pixels; below this the crop is mostly interpolation


class _Inception(nn.Module):
    def __init__(self, inp: int, a: int, b: int, c: int, d: int):
        super().__init__()

        def branch(out, dilation):
            return nn.Sequential(nn.Conv2d(inp, out, 1), nn.ReLU(),
                                 nn.Conv2d(out, out, 3, padding=dilation, dilation=dilation),
                                 nn.ReLU())

        self.branches = nn.ModuleList([nn.Sequential(nn.Conv2d(inp, a, 1), nn.ReLU()),
                                       branch(b, 1), branch(c, 2), branch(d, 3)])
        self.norm = nn.BatchNorm2d(a + b + c + d, eps=1e-3)

    def forward(self, x):
        return nn.functional.max_pool2d(
            self.norm(torch.cat([f(x) for f in self.branches], 1)), 2)


class MesoInception4(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            _Inception(3, 1, 4, 4, 2), _Inception(11, 2, 4, 4, 2),
            nn.Conv2d(12, 16, 5, padding=2), nn.ReLU(), nn.BatchNorm2d(16, eps=1e-3),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 16, 5, padding=2), nn.ReLU(), nn.BatchNorm2d(16, eps=1e-3),
            nn.MaxPool2d(4))
        self.head = nn.Sequential(nn.Linear(1024, 16), nn.LeakyReLU(0.1), nn.Linear(16, 1))

    def forward(self, x):
        # Channels last before flattening, the order the weights were trained in.
        return torch.sigmoid(self.head(self.body(x).permute(0, 2, 3, 1).flatten(1))).squeeze(1)


@functools.lru_cache(maxsize=1)
def load() -> MesoInception4:
    net = MesoInception4()
    net.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location="cpu"))
    return net.eval().to(device())


@torch.inference_mode()
def score(faces: list[Image.Image]) -> np.ndarray:
    """P(forged) for images already cropped to a face."""
    net = load()
    x = np.stack([np.asarray(f.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
                  for f in faces]).astype(np.float32) / 255
    t = torch.from_numpy(x).permute(0, 3, 1, 2).to(next(net.parameters()).device)
    return 1.0 - net(t).cpu().numpy()


def find_faces(img: Image.Image) -> list[tuple[int, int, int, int]]:
    """Face boxes ``(left, top, right, bottom)``, largest first, margin included."""
    import cv2

    # The finder is for small faces; a bounded copy keeps large photos fast.
    s = min(1.0, 1024 / max(img.size))
    small = img.convert("RGB").resize([max(1, round(d * s)) for d in img.size])
    finder = cv2.FaceDetectorYN.create(str(DETECTOR), "", small.size, MIN_CONFIDENCE)
    _, found = finder.detect(np.asarray(small)[:, :, ::-1].copy())
    boxes = []
    for x, y, w, h in ([] if found is None else found[:, :4] / s):
        if min(w, h) < MIN_FACE:
            continue
        mx, my = w * MARGIN, h * MARGIN
        boxes.append((max(0, int(x - mx)), max(0, int(y - my)),
                      min(img.width, int(x + w + mx)), min(img.height, int(y + h + my))))
    return sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))


def analyze(img: Image.Image) -> list[dict]:
    """One ``{"box", "prob_forged"}`` per face found; empty if there are none."""
    img = img.convert("RGB")
    boxes = find_faces(img)
    if not boxes:
        return []
    return [{"box": list(b), "prob_forged": round(float(p), 4)}
            for b, p in zip(boxes, score([img.crop(b) for b in boxes]))]
