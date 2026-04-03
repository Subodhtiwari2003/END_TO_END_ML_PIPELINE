"""
Metrics utilities — precision, recall, F1 per class and weighted average.
"""

import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sklearn.metrics import classification_report

CLASSES = ["cow", "buffalo", "goat", "sheep"]


def evaluate(y_true, y_pred, output_dict: bool = False):
    """
    Args:
        y_true: list of int ground-truth labels
        y_pred: list of int predicted labels
        output_dict: if True, return dict; else print and return dict
    Returns:
        dict with per-class precision/recall/f1 and weighted averages
    """
    report = classification_report(
        y_true, y_pred,
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,   # Fix: avoid warnings when a class has no predictions
    )
    if not output_dict:
        print(classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0))
    return report
