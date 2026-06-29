"""Download and extract MovieLens 1M dataset from GroupLens."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
ML_DIR = RAW / "ml-1m"
ZIP_PATH = RAW / "ml-1m.zip"
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if ML_DIR.exists() and (ML_DIR / "ratings.dat").exists():
        print(f"MovieLens 1M already present at {ML_DIR}")
        return

    print(f"Downloading MovieLens 1M from {URL} ...")
    urlretrieve(URL, ZIP_PATH)
    print("Extracting...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(RAW)
    # zip extracts to ml-1m/
    if not (ML_DIR / "ratings.dat").exists():
        raise FileNotFoundError("Extraction failed: ratings.dat not found")
    print(f"MovieLens 1M ready at {ML_DIR}")
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()


if __name__ == "__main__":
    main()
