"""
download_data.py
----------------
Downloads datasets from Kaggle using the Kaggle API.

Usage:
    python src/download_data.py

Requirements:
    - kaggle.json at C:\\Users\\<you>\\.kaggle\\kaggle.json
    - pip install kaggle
"""

import os
import subprocess
import sys
import zipfile

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

DATASETS = [
    # (type, slug, description)
    ("competition", "indian-railways-predict-train-delay", "1.5M Train Delay (Primary)"),
    ("dataset", "priyamchoksi/irctc-trains", "IRCTC Train Info / Timetables"),
]


def check_kaggle_credentials():
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(kaggle_json):
        print("[ERROR] kaggle.json not found!")
        print("  1. Go to https://www.kaggle.com → Account → Create New API Token")
        print(f"  2. Save the file to: {kaggle_json}")
        sys.exit(1)
    print(f"[✓] Kaggle credentials found at {kaggle_json}")


def download_competition(slug: str, desc: str):
    print(f"\n[↓] Downloading competition dataset: {desc}")
    cmd = ["kaggle", "competitions", "download", "-c", slug, "-p", RAW_DIR]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[WARN] Could not download competition '{slug}'.")
        print(f"       You may need to accept competition rules at: https://www.kaggle.com/c/{slug}")
        print(f"       STDERR: {result.stderr.strip()}")
    else:
        print(f"[✓] Downloaded: {slug}")
        _unzip_all(RAW_DIR)


def download_dataset(slug: str, desc: str):
    print(f"\n[↓] Downloading dataset: {desc}")
    cmd = ["kaggle", "datasets", "download", "-d", slug, "-p", RAW_DIR, "--unzip"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[WARN] Could not download '{slug}'. STDERR: {result.stderr.strip()}")
    else:
        print(f"[✓] Downloaded and unzipped: {slug}")


def _unzip_all(directory: str):
    """Unzip any .zip files found in the directory."""
    for f in os.listdir(directory):
        if f.endswith(".zip"):
            zip_path = os.path.join(directory, f)
            print(f"  Extracting {f}...")
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(directory)
            os.remove(zip_path)


def list_raw_files():
    print(f"\n[Files in data/raw/]")
    files = os.listdir(RAW_DIR)
    if not files:
        print("  (empty — download may have failed, check messages above)")
    for f in sorted(files):
        size = os.path.getsize(os.path.join(RAW_DIR, f))
        print(f"  {f:<50} {size/1e6:>8.1f} MB")


if __name__ == "__main__":
    check_kaggle_credentials()
    for dtype, slug, desc in DATASETS:
        if dtype == "competition":
            download_competition(slug, desc)
        else:
            download_dataset(slug, desc)
    list_raw_files()
    print("\n[✓] Data download complete. Next: run notebooks/01_eda.ipynb")
