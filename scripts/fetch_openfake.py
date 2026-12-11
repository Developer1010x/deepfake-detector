"""Sample a second, unrelated test set: OpenFake (CC BY-NC 4.0; evaluation only).

Training and testing on one dataset cannot tell "detects generated images" from
"knows how that dataset was built". OpenFake has different real photographs and
much newer generators. The test split is over a hundred GB, so this reads a few
evenly spaced parquet row groups over HTTP range requests and keeps only a
lossless 256 px native-pixel centre crop of each image.

    python3 -m scripts.fetch_openfake        # writes datasets/openfake/ (git-ignored)
"""

from __future__ import annotations

import io
import json
import sys
import urllib.request

import pyarrow.parquet as pq
from PIL import Image

from scripts import benchmark as b

REPO = "ComplexDataLab/OpenFake"
OUT = b.ROOT / "datasets" / "openfake"
UA = {"User-Agent": "deepfake-detector/1.0 (+dataset fetch)"}
SHARDS = 13


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA, method="HEAD"),
                                    timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        rng = {"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        with urllib.request.urlopen(urllib.request.Request(self.url, headers={**UA, **rng}),
                                    timeout=300) as r:
            data = r.read()
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def revision() -> str:
    with urllib.request.urlopen(urllib.request.Request(
            f"https://huggingface.co/api/datasets/{REPO}", headers=UA), timeout=60) as r:
        return json.load(r)["sha"]


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rev, meta = revision(), []
    for s in range(SHARDS):
        url = (f"https://huggingface.co/datasets/{REPO}/resolve/{rev}/core/"
               f"test-{s:05d}-of-{SHARDS:05d}.parquet")
        f = pq.ParquetFile(io.BufferedReader(RangeFile(url), 1 << 20))
        g = f.metadata.num_row_groups // 2
        info = f.metadata.row_group(g)
        print(f"shard {s}: {f.metadata.num_row_groups} groups; reading {info.num_rows} rows, "
              f"{info.total_byte_size / 1e6:.0f} MB")
        if info.total_byte_size > 600e6:
            print("  skipped: row group too large")
            continue
        for row in f.read_row_group(g, columns=["image", "label", "model", "release_date"]).to_pylist():
            data = row["image"]["bytes"]
            try:
                img = Image.open(io.BytesIO(data))
                fmt, size = img.format, img.size
                crop = b.normalise(img, "crop")
            except (ValueError, OSError):
                continue
            name = f"{len(meta):05d}.png"
            crop.save(OUT / name)
            meta.append({"file": name, "label": row["label"], "model": row["model"],
                         "release_date": row["release_date"], "format": fmt, "size": size})
        (OUT / "manifest.json").write_text(json.dumps({"repo": REPO, "revision": rev,
                                                       "images": meta}, indent=1))
        print(f"  {len(meta)} images so far")
    return 0 if meta else 1


if __name__ == "__main__":
    sys.exit(main())
