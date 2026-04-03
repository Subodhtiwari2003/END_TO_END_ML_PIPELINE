"""
ResNet18 classification model for 4-class livestock recognition.
"""

import torch.nn as nn
from torchvision import models


def get_model(num_classes: int = 4):
    # Fix: pretrained=True is deprecated — use weights= API instead
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)

    # Freeze backbone; only train the custom head
    for param in model.parameters():
        param.requires_grad = False

    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, num_classes),
    )

    return model
