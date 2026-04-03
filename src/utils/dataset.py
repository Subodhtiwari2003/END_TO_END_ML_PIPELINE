"""
AnimalDataset — loads images from a class-subfolder layout:

    root_dir/
        cow/      img1.jpg ...
        buffalo/  img1.jpg ...
        goat/     img1.jpg ...
        sheep/    img1.jpg ...

Works with .jpg, .jpeg, .png, .webp, .bmp images.
"""

import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

CLASS_MAP = {"cow": 0, "buffalo": 1, "goat": 2, "sheep": 3}


class AnimalDataset(Dataset):
    def __init__(self, root_dir: str, train: bool = True):
        self.root_dir = root_dir
        self.image_paths = []
        self.labels = []

        # Fix: graceful handling when a class folder is missing
        for cls, idx in CLASS_MAP.items():
            cls_folder = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_folder):
                print(f"[WARN] Class folder not found, skipping: {cls_folder}")
                continue
            for fname in os.listdir(cls_folder):
                if os.path.splitext(fname)[1].lower() in SUPPORTED_EXTS:
                    self.image_paths.append(os.path.join(cls_folder, fname))
                    self.labels.append(idx)

        # Fix: add ImageNet normalization (was missing in original)
        if train:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            # Fix: return a blank tensor instead of crashing the DataLoader
            print(f"[WARN] Skipping corrupt image {path}: {e}")
            img = Image.new("RGB", (224, 224))
        return self.transform(img), self.labels[idx]
