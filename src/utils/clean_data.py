"""
Scan the dataset and remove / report corrupted or unreadable image files.

Run from repo root:
    python src/utils/clean_data.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from PIL import Image

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}


def clean_images(folder: str, remove: bool = False):
    """
    Walk `folder` and verify every image.
    Args:
        folder: root directory to scan
        remove: if True, delete corrupted files; if False, just report them
    """
    corrupted = []
    total = 0

    for root, _, files in os.walk(folder):
        for fname in files:
            if os.path.splitext(fname)[1].lower() not in SUPPORTED_EXTS:
                continue
            path = os.path.join(root, fname)
            total += 1
            try:
                # Fix: img.verify() closes the file — need to reopen to check mode
                with Image.open(path) as img:
                    img.verify()
                # Re-open to check it can actually be decoded (verify doesn't decode)
                with Image.open(path) as img:
                    img.convert("RGB")
            except Exception as e:
                corrupted.append((path, str(e)))
                if remove:
                    print(f"Removing corrupted: {path}  ({e})")
                    os.remove(path)
                else:
                    print(f"Corrupted (not removed): {path}  ({e})")

    print(f"\nScanned {total} images — {len(corrupted)} corrupted")
    return corrupted


if __name__ == "__main__":
    data_dir = os.path.join(ROOT, "data", "raw", "ML-assignment-dataset")
    clean_images(data_dir, remove=False)
