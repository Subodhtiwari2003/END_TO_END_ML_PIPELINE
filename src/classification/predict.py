"""
Single-image inference for the livestock classifier.
"""

import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

CLASSES = ["cow", "buffalo", "goat", "sheep"]

# Fix: add ImageNet normalization (was missing — reduces accuracy without it)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def predict(model, image_path: str):
    """
    Returns (predicted_label: str, confidence: float).
    Handles WEBP and all PIL-supported formats.
    """
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"[WARN] Cannot open {image_path}: {e}")
        return "unknown", 0.0

    img = transform(image).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        output = model(img)
        probs = F.softmax(output, dim=1)

    confidence, pred = torch.max(probs, 1)
    return CLASSES[pred.item()], round(confidence.item(), 4)
