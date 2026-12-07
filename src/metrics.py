"""Evaluation metrics implemented by us with NumPy, plus the shared experiment log."""
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C


def confusion_matrix(y_true, y_pred, k: int) -> np.ndarray:
    """cm[i, j] = number of images of true class i predicted as class j."""
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def scores(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(float)
    pred_pos = cm.sum(0)
    true_pos = cm.sum(1)
    precision = np.divide(tp, pred_pos, out=np.zeros_like(tp), where=pred_pos > 0)
    recall = np.divide(tp, true_pos, out=np.zeros_like(tp), where=true_pos > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    present = true_pos > 0  # only average over classes that appear in this split
    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_class_f1": f1,
        "precision": precision,
        "recall": recall,
    }


def plot_confusion(cm, classes, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    vmax = cm.max() if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > vmax / 2 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


LOG_FIELDS = ["id", "time", "approach", "what_changed", "data_version", "n_train", "augmentation",
              "epochs", "lr", "params", "val_macro_f1", "test_accuracy", "test_macro_f1",
              "train_seconds", "model_file"]


def log_experiment(row: dict) -> int:
    """Append one row to results/experiments.csv (the comparison table). Returns its id."""
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    exists = C.EXPERIMENTS_CSV.exists()
    n = 0
    if exists:
        with open(C.EXPERIMENTS_CSV, encoding="utf-8") as f:
            n = sum(1 for _ in csv.DictReader(f))
    row = {**{k: "" for k in LOG_FIELDS}, **row, "id": n + 1, "time": datetime.now().strftime("%Y-%m-%d %H:%M")}
    with open(C.EXPERIMENTS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row[k] for k in LOG_FIELDS})
    return n + 1
