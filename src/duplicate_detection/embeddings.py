"""
Extract 512-dim L2-normalized embeddings using ResNet18 (no classification head).
"""

import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import numpy as np
from torchvision import models, transforms
from PIL import Image

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

# Fix: use weights= API instead of deprecated pretrained=True
_weights = models.ResNet18_Weights.IMAGENET1K_V1
_backbone = models.resnet18(weights=_weights)
_backbone = torch.nn.Sequential(*list(_backbone.children())[:-1])  # remove FC layer
_backbone.eval()

# Fix: add ImageNet normalization (was missing — embeddings were on raw [0,1] tensors)
_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def get_embedding(image_path: str) -> np.ndarray:
    """
    Returns a 512-dim L2-normalized embedding vector.
    Returns a zero vector on error (so the pipeline doesn't crash).
    """
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"[WARN] Cannot open {image_path}: {e}")
        return np.zeros(512, dtype=np.float32)

    tensor = _transform(img).unsqueeze(0)

    with torch.no_grad():
        emb = _backbone(tensor)

    emb = emb.flatten().numpy()

    # L2-normalize so cosine similarity = dot product
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm

    return emb.astype(np.float32)


def get_embeddings_batch(image_paths: list) -> np.ndarray:
    """Embed a list of images; returns (N, 512) array."""
    return np.stack([get_embedding(p) for p in image_paths])
