"""
Evaluate a trained model and print classification report.
"""

import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from sklearn.metrics import classification_report

CLASSES = ["cow", "buffalo", "goat", "sheep"]


def evaluate_model(model, dataloader):
    """
    Run inference on a DataLoader and print precision/recall/F1 per class.
    """
    model.eval()  # Fix: original forgot to set eval mode
    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in dataloader:
            outputs = model(images)
            preds = outputs.argmax(dim=1)

            y_true.extend(labels.cpu().numpy())   # Fix: .cpu() before .numpy()
            y_pred.extend(preds.cpu().numpy())

    print(classification_report(y_true, y_pred, target_names=CLASSES))
    return y_true, y_pred
