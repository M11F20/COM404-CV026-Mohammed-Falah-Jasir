"""Download and extract the Stanford Dogs images (~760 MB) into data/raw/.

Run from the repository root:  python data/download_data.py
The archive is NOT committed to git (data/raw/ is git-ignored).
Source: http://vision.stanford.edu/aditya86/ImageNetDogs/
"""
import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

URLS = (
    "http://vision.stanford.edu/aditya86/ImageNetDogs/images.tar",
    "https://vision.stanford.edu/aditya86/ImageNetDogs/images.tar",
)
EXPECTED_IMAGES = 20580  # official total for the 120 breeds

RAW = Path(__file__).resolve().parent / "raw"
TAR = RAW / "images.tar"


def _progress(block, block_size, total):
    done = block * block_size
    if total > 0:
        pct = min(100, 100 * done / total)
        sys.stdout.write(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB ({pct:5.1f}%)")
    else:
        sys.stdout.write(f"\r  {done / 1e6:7.1f} MB")
    sys.stdout.flush()


def download() -> None:
    if TAR.exists() and TAR.stat().st_size > 100_000_000:
        print(f"Archive already present: {TAR}")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in URLS:
        try:
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, TAR, _progress)
            print()
            return
        except Exception as err:  # noqa: BLE001 - try the next URL
            last_err = err
            print(f"\n  failed: {err}")
    sys.exit(f"Download failed ({last_err}). Download images.tar manually from "
             f"http://vision.stanford.edu/aditya86/ImageNetDogs/ and put it in {RAW}")


def extract() -> None:
    images = RAW / "Images"
    if images.is_dir() and any(images.iterdir()):
        print(f"Already extracted: {images}")
        return
    print("Extracting ...")
    with tarfile.open(TAR) as tf:
        for member in tf:  # refuse path traversal
            target = (RAW / member.name).resolve()
            if RAW.resolve() not in target.parents and target != RAW.resolve():
                sys.exit(f"Unsafe path in archive: {member.name}")
        try:
            tf.extractall(RAW, filter="data")
        except TypeError:  # Python without the extraction-filter backport
            tf.extractall(RAW)


def verify() -> None:
    images = RAW / "Images"
    n_breeds = sum(1 for d in images.iterdir() if d.is_dir())
    n_imgs = sum(1 for _ in images.rglob("*.jpg"))
    print(f"Found {n_breeds} breeds and {n_imgs} images")
    if n_breeds != 120 or n_imgs != EXPECTED_IMAGES:
        print(f"WARNING: expected 120 breeds / {EXPECTED_IMAGES} images")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete-tar", action="store_true", help="remove images.tar after extraction")
    args = ap.parse_args()
    download()
    extract()
    verify()
    if args.delete_tar and TAR.exists():
        TAR.unlink()
        print("Removed images.tar")
