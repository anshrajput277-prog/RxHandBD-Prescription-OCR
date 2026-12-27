"""Download and extract the official RxHandBD dataset (Zenodo, MIT license)."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path


ZENODO_URL = "https://zenodo.org/api/records/18478741/files/RxHandBD.zip/content"
EXPECTED_MD5 = "c096859fcccb33655edaf34e4c1e7a06"


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    data_dir = Path("data")
    extract_dir = data_dir / "rxhandbd"
    zip_path = data_dir / "RxHandBD.zip"
    data_dir.mkdir(parents=True, exist_ok=True)

    if not zip_path.exists():
        print(f"Downloading RxHandBD.zip from Zenodo ({ZENODO_URL}) ...")
        urllib.request.urlretrieve(ZENODO_URL, zip_path)

    digest = md5_file(zip_path)
    print(f"Downloaded: {zip_path} ({zip_path.stat().st_size:,} bytes) | MD5: {digest}")
    if digest != EXPECTED_MD5:
        raise ValueError(f"MD5 mismatch! Expected {EXPECTED_MD5}, got {digest}")

    if not (extract_dir / "Train_Label.csv").exists():
        print(f"Extracting -> {extract_dir} ...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        print("Done! Dataset is ready at data/rxhandbd/")
    else:
        print("Dataset already extracted at data/rxhandbd/")


if __name__ == "__main__":
    main()
