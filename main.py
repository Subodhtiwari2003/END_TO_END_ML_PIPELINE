"""
End-to-end inference pipeline.

Run from the repo ROOT:
    python main.py

Options (env vars):
    DATA_DIR   — path to image folder (default: data/raw/ML-assignment-dataset)
    MODEL_CKPT — path to trained model checkpoint (default: outputs/model.pth)
    OUTPUT_CSV — output CSV path (default: outputs/results.csv)
"""

import os
import sys

# ── Fix: ensure repo root is on sys.path so `src.*` imports always work ───────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pandas as pd

from src.classification.model import get_model
from src.classification.predict import predict
from src.duplicate_detection.embeddings import get_embedding
from src.duplicate_detection.similarity import compute_similarity
from src.duplicate_detection.clustering import group_duplicates

# ── Config ─────────────────────────────────────────────────────────────────────
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

DATA_DIR   = os.environ.get("DATA_DIR",   os.path.join(ROOT, "data", "raw", "ML-assignment-dataset"))
MODEL_CKPT = os.environ.get("MODEL_CKPT", os.path.join(ROOT, "outputs", "model.pth"))
OUTPUT_CSV = os.environ.get("OUTPUT_CSV", os.path.join(ROOT, "outputs", "results.csv"))

# ── Collect images ─────────────────────────────────────────────────────────────
# Fix: original used os.listdir on the root (flat) — now recurses into subfolders
image_paths = []
for dirpath, _, filenames in os.walk(DATA_DIR):
    for fname in filenames:
        if os.path.splitext(fname)[1].lower() in SUPPORTED_EXTS:
            image_paths.append(os.path.join(dirpath, fname))

image_paths.sort()

if not image_paths:
    print(f"[ERROR] No images found in {DATA_DIR}")
    sys.exit(1)

print(f"Found {len(image_paths)} images in {DATA_DIR}")

# ── Load model ─────────────────────────────────────────────────────────────────
import torch
model = get_model()

if os.path.exists(MODEL_CKPT):
    model.load_state_dict(torch.load(MODEL_CKPT, map_location="cpu"))
    print(f"Loaded checkpoint: {MODEL_CKPT}")
else:
    print(f"[WARN] No checkpoint at {MODEL_CKPT} — using random head weights (run train.py first)")

model.eval()

# ── Classification + embedding extraction ─────────────────────────────────────
results = []
embeddings = []

for i, path in enumerate(image_paths, 1):
    label, confidence = predict(model, path)
    emb = get_embedding(path)

    results.append({
        "image_name":     os.path.basename(path),
        "predicted_label": label,
        "confidence_score": confidence,
    })
    embeddings.append(emb)

    if i % 10 == 0 or i == len(image_paths):
        print(f"  Processed {i}/{len(image_paths)}")

# ── Duplicate detection ────────────────────────────────────────────────────────
print("Computing similarity matrix...")
sim_matrix = compute_similarity(embeddings)
groups = group_duplicates(sim_matrix)

# ── Merge & save ───────────────────────────────────────────────────────────────
for i, row in enumerate(results):
    row["duplicate_group_id"] = groups[i]

os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
df = pd.DataFrame(results)
df.to_csv(OUTPUT_CSV, index=False)
print(f"\nResults saved → {OUTPUT_CSV}")
print(df.head(10).to_string(index=False))
