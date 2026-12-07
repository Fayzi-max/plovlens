"""Shared settings for the whole PlovLens pipeline.

Change CLASSES here if the team adds or drops a dish; every script reads it.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"              # data/raw/<dish>/<photo>.jpg  (labels = folder names)
PROCESSED_DIR = ROOT / "data" / "processed"  # cleaned + resized copies
SPLITS_CSV = ROOT / "data" / "splits.csv"    # which image is train / val / test
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
EXPERIMENTS_CSV = RESULTS_DIR / "experiments.csv"

# Dishes the model knows. Folder names in data/raw must match these exactly.
CLASSES = [
    "plov",
    "samsa",
    "lagman",
    "manti",
    "shashlik",
    "chuchvara",
    "dimlama",
    "shurpa",
    "non",
    "achichuk",
]

IMG_SIZE = 128          # images are resized to IMG_SIZE x IMG_SIZE before training
SAVE_SIZE = 160         # cleaned images are stored slightly larger so random crops have room
SEED = 42

# Cleaning thresholds (tune after looking at the before/after report)
MIN_SIDE = 100          # drop images smaller than this (pixels, shortest side)
BLUR_THRESHOLD = 60.0   # variance of Laplacian below this = too blurry
HASH_DISTANCE = 5       # dHash Hamming distance <= this = duplicate

# Split ratios (by plate, not by photo)
VAL_RATIO = 0.15
TEST_RATIO = 0.15
