"""Loading the split images for PyTorch, plus normalization and augmentation."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C


def version_num(v: str) -> int:
    digits = "".join(ch for ch in v if ch.isdigit())
    return int(digits) if digits else 0


def load_rows(split: str, data_version: str = None):
    """Rows of splits.csv for one split. With data_version="v1", only images added
    in v1 are used for train/val (test is always the full fixed test set)."""
    if not C.SPLITS_CSV.exists():
        sys.exit("data/splits.csv not found - run  python src/clean.py  and  python src/split.py  first.")
    with open(C.SPLITS_CSV, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    if data_version and split != "test":
        rows = [r for r in rows if version_num(r["version"]) <= version_num(data_version)]
    return rows


class FoodDataset(Dataset):
    """Images are small (160x160), so they are all kept in memory for speed."""

    def __init__(self, rows, transform):
        self.labels = [C.CLASSES.index(r["class"]) for r in rows]
        self.images = [Image.open(C.PROCESSED_DIR / r["file"]).convert("RGB") for r in rows]
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


def mean_std(rows):
    """Per-channel mean and std of the training images (computed by us, used to normalize)."""
    s = np.zeros(3)
    sq = np.zeros(3)
    n = 0
    for r in rows:
        a = np.asarray(Image.open(C.PROCESSED_DIR / r["file"]).convert("RGB"), dtype=np.float64) / 255.0
        a = a.reshape(-1, 3)
        s += a.sum(0)
        sq += (a ** 2).sum(0)
        n += a.shape[0]
    mean = s / n
    std = np.sqrt(sq / n - mean ** 2)
    return mean.tolist(), std.tolist()


def eval_transform(mean, std, size=C.IMG_SIZE):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean, std)])


def train_transform(mean, std, augment: bool, size=C.IMG_SIZE):
    if not augment:
        return eval_transform(mean, std, size)
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.7, 1.0)),   # zoom / framing changes
        T.RandomHorizontalFlip(),                      # plates look the same mirrored
        T.RandomRotation(15),                          # phone held at an angle
        T.ColorJitter(0.25, 0.25, 0.2, 0.02),          # different lighting in cafes / homes
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


def preprocess_pil(img: Image.Image, mean, std, size=C.IMG_SIZE) -> torch.Tensor:
    """Same preprocessing the app uses for a single uploaded photo -> 1xCxHxW tensor."""
    from clean import square_resize
    img = square_resize(img.convert("RGB"), C.SAVE_SIZE)
    return eval_transform(mean, std, size)(img).unsqueeze(0)
