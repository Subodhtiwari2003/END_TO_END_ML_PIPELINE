"""
FastAPI inference API for the livestock classifier.

Run from repo ROOT:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    GET  /health                 — liveness check
    POST /predict                — classify a single uploaded image
    POST /predict/batch          — classify multiple uploaded images
    GET  /predict?image_path=... — classify by file path on server (original broken endpoint replaced)
"""

import sys
import os

# Fix: ensure repo root is importable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import io
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
from typing import List

from src.classification.model import get_model

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Animal Classification API",
    description="Livestock image classifier — Cow, Buffalo, Goat, Sheep",
    version="1.0.0",
)

CLASSES = ["cow", "buffalo", "goat", "sheep"]

# Fix: add ImageNet normalization (missing in original predict endpoint)
_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ── Load model once at startup ─────────────────────────────────────────────────
_model = None

def _get_model():
    global _model
    if _model is None:
        _model = get_model()
        ckpt = os.path.join(ROOT, "outputs", "model.pth")
        if os.path.exists(ckpt):
            _model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        _model.eval()
    return _model


# ── Helpers ────────────────────────────────────────────────────────────────────
def _classify_pil(img: Image.Image):
    model = _get_model()
    tensor = _transform(img).unsqueeze(0)
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0]
    conf, idx = probs.max(0)
    return {
        "predicted_label": CLASSES[idx.item()],
        "confidence_score": round(conf.item(), 4),
        "all_scores": {c: round(p, 4) for c, p in zip(CLASSES, probs.tolist())},
    }


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    """Liveness probe."""
    return {"status": "ok", "classes": CLASSES}


# Fix: original /predict only accepted a plain float — completely wrong.
# Replaced with a proper image upload endpoint.
@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    """
    Classify a single uploaded image.
    Returns predicted label, confidence, and per-class scores.
    """
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot read image: {e}")

    result = _classify_pil(img)
    result["image_name"] = file.filename
    return result


@app.post("/predict/batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    """
    Classify multiple uploaded images in one call.
    """
    results = []
    for file in files:
        try:
            contents = await file.read()
            img = Image.open(io.BytesIO(contents)).convert("RGB")
            r = _classify_pil(img)
            r["image_name"] = file.filename
        except Exception as e:
            r = {"image_name": file.filename, "error": str(e)}
        results.append(r)
    return JSONResponse(content={"results": results})


@app.get("/predict/by-path")
def predict_by_path(image_path: str = Query(..., description="Absolute path to image on server")):
    """
    Classify an image by its file-system path (server-side).
    Useful for batch testing without uploading files.
    """
    if not os.path.isfile(image_path):
        raise HTTPException(status_code=404, detail=f"File not found: {image_path}")
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot open image: {e}")

    result = _classify_pil(img)
    result["image_name"] = os.path.basename(image_path)
    return result
