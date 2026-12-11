"""Choose the compute device, and check that it gives the same answers as the CPU.

Order: ``DEEPFAKE_DEVICE`` if set (``cuda``, ``cuda:1``, ``mps``, ``cpu``), else
NVIDIA CUDA, else Apple MPS, else CPU.

    python3 -m deepfake_detector.device      # on a new machine: hardware report, parity, throughput

Exits non-zero if the accelerator disagrees with the CPU, so an installer can
stop rather than serve wrong scores.
"""

from __future__ import annotations

import functools
import os
import sys
import time


@functools.lru_cache(maxsize=1)
def device():
    import torch

    want = os.environ.get("DEEPFAKE_DEVICE", "").strip()
    if want:
        dev = torch.device(want)
        # A GPU asked for by name must not quietly become a CPU run.
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"DEEPFAKE_DEVICE={want}, but this PyTorch build sees no "
                               "NVIDIA GPU (check nvidia-smi, and torch.version.cuda)")
        if dev.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError(f"DEEPFAKE_DEVICE={want}, but MPS is unavailable")
        return dev
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe() -> str:
    import torch

    d = device()
    if d.type == "cuda":
        p = torch.cuda.get_device_properties(d)
        return f"{d}: {p.name}, {p.total_memory / 2**30:.1f} GiB, CUDA {torch.version.cuda}"
    return str(d)


def main() -> int:
    import torch
    from torchvision.models import resnet18

    print(f"torch {torch.__version__}; CUDA build: {torch.version.cuda}; device {describe()}")
    torch.manual_seed(0)
    net = resnet18(weights=None).eval()     # random weights: no download needed
    x = torch.randn(32, 3, 256, 256)
    d = device()
    with torch.inference_mode():
        ref = net(x)
        net, x = net.to(d), x.to(d)
        got = net(x).cpu()                  # also warms up the device
        t, n = time.perf_counter(), 10
        for _ in range(n):
            net(x).sum().item()             # .item() waits for the device
        dt = time.perf_counter() - t
    worst = float((got - ref).abs().max() / ref.abs().max())
    print(f"largest relative difference from CPU: {worst:.1e}")
    print(f"ResNet-18 forward pass, batch 32 at 256 px: {32 * n / dt:.0f} images/s")
    if worst > 1e-3:
        print("FAIL: accelerator and CPU disagree", file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
