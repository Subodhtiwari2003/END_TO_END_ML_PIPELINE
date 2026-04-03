"""
Train ResNet18 classifier on the livestock dataset.

Run from the repo ROOT:
    python -m src.classification.train

Or with the helper script:
    python run_train.py
"""

import sys
import os

# ── Fix: make the repo root importable regardless of how the script is called ──
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim

from src.utils.dataset import AnimalDataset
from src.classification.model import get_model

# ── Dataset ────────────────────────────────────────────────────────────────────
# The dataset folder must have one sub-folder per class, e.g.:
#   data/raw/ML-assignment-dataset/cow/img1.jpg
#   data/raw/ML-assignment-dataset/buffalo/img1.jpg  ...
DATA_DIR = os.path.join(ROOT, "data", "raw", "ML-assignment-dataset")

dataset = AnimalDataset(DATA_DIR)

if len(dataset) == 0:
    raise RuntimeError(
        f"No images found in {DATA_DIR}.\n"
        "Make sure the dataset is organised into class sub-folders:\n"
        "  data/raw/ML-assignment-dataset/cow/\n"
        "  data/raw/ML-assignment-dataset/buffalo/\n"
        "  data/raw/ML-assignment-dataset/goat/\n"
        "  data/raw/ML-assignment-dataset/sheep/"
    )

loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)

# ── Model ──────────────────────────────────────────────────────────────────────
model = get_model()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print(f"Training on {device}  |  {len(dataset)} images  |  {len(loader)} batches/epoch")

# ── Training loop ──────────────────────────────────────────────────────────────
for epoch in range(5):
    model.train()
    total_loss = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()          # ← moved BEFORE forward pass (was after)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1}/5  |  Loss: {total_loss:.4f}")

# ── Save checkpoint ────────────────────────────────────────────────────────────
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
ckpt_path = os.path.join(ROOT, "outputs", "model.pth")
torch.save(model.state_dict(), ckpt_path)
print(f"Model saved → {ckpt_path}")
