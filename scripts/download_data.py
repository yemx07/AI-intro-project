"""Download + unpack the public Rock-Paper-Scissors dataset and write the split.

Dataset
-------
``rps.zip`` and ``rps-test-set.zip`` are the image sets published by
Laurence Moroney for the TensorFlow "Rock Paper Scissors" tutorial and hosted
on Google Cloud Storage:

* https://storage.googleapis.com/download.tensorflow.org/data/rps.zip
* https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip

2520 training images (840 per class) + 372 test images (124 per class),
300x300 PNG, hand on a white background.  The archives are **not** committed
to the repository (200 MB); this script reproduces them byte-for-byte.

Output layout::

    data/raw/train/{rock,paper,scissors}/*.png
    data/raw/test/{rock,paper,scissors}/*.png
    data/splits/split_seed42.json      # stratified split, committed

Usage::

    python scripts/download_data.py                # download if needed
    python scripts/download_data.py --zip-dir DIR  # use local archives
    python scripts/download_data.py --force        # re-extract
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rps.config import CLASSES, DATASET_URL, RAW_DIR, ensure_dirs  # noqa: E402
from rps.data import (collect_samples, make_splits, write_split)  # noqa: E402

TEST_URL = "https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip"
ARCHIVES = {"train": (DATASET_URL, "rps.zip"),
            "test": (TEST_URL, "rps-test-set.zip")}
#: Expected image count per class, used as an integrity check.
EXPECTED = {"train": 840, "test": 124}


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    # Only draw the bar on a real terminal; redirected output would be
    # flooded with one line per network chunk.
    if total_size <= 0 or not sys.stdout.isatty():
        return
    done = min(block_num * block_size, total_size)
    pct = done * 100 / total_size
    bar = "#" * int(pct // 2)
    sys.stdout.write(f"\r  [{bar:<50}] {pct:5.1f}%  "
                     f"{done / 1e6:6.1f}/{total_size / 1e6:.1f} MB")
    sys.stdout.flush()


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"  cached: {dest}")
        return dest
    print(f"  downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp, _progress)
    print()
    tmp.replace(dest)
    return dest


def extract(zip_path: Path, split: str) -> None:
    """Unpack ``<top>/<class>/*.png`` into ``data/raw/<split>/<class>/``."""
    target = RAW_DIR / split
    if target.exists() and any(target.rglob("*.png")):
        print(f"  already extracted: {target}")
        return
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            if member.endswith("/"):
                continue
            parts = Path(member).parts
            classes = [p for p in parts[:-1] if p.lower() in CLASSES]
            if not classes:
                continue
            out_dir = target / classes[-1].lower()
            out_dir.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, open(out_dir / Path(member).name, "wb") as dst:
                dst.write(src.read())
    print(f"  extracted -> {target}")


def verify() -> None:
    for split, expected in EXPECTED.items():
        for label in CLASSES:
            count = len(list((RAW_DIR / split / label).glob("*.png")))
            status = "ok" if count == expected else "MISMATCH"
            print(f"  {split:5s} {label:9s} {count:4d} images  [{status}]")
            if count != expected:
                raise SystemExit(
                    f"expected {expected} images for {split}/{label}, found "
                    f"{count}; delete data/raw and re-run with --force"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip-dir", type=Path, default=None,
                        help="directory containing already downloaded archives")
    parser.add_argument("--force", action="store_true",
                        help="re-extract even if data/raw is populated")
    args = parser.parse_args()

    ensure_dirs()
    if args.force and RAW_DIR.exists():
        import shutil
        shutil.rmtree(RAW_DIR)

    print("[1/4] fetching archives")
    zip_paths: dict[str, Path] = {}
    for split, (url, name) in ARCHIVES.items():
        if args.zip_dir is not None and (args.zip_dir / name).exists():
            zip_paths[split] = args.zip_dir / name
            print(f"  using local archive: {zip_paths[split]}")
        else:
            zip_paths[split] = download(url, RAW_DIR.parent / "downloads" / name)

    print("[2/4] extracting")
    for split in ARCHIVES:
        extract(zip_paths[split], split)

    print("[3/4] verifying image counts")
    verify()

    print("[4/4] building stratified split")
    samples = collect_samples(RAW_DIR)
    split = make_splits(samples)
    split_path = write_split(split)
    print(f"  strategy   : {split['strategy']}")
    print(f"  counts     : {split['counts']}")
    print(f"  split file : {split_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())