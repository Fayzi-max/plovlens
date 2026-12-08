"""Re-score every saved model on the current test set and update results/experiments.csv.

Used once after the 2026-12-08 data audit removed 3 non-food images from the test set
(227 -> 224 images). The models are NOT retrained here: only their test scores are
recomputed, so all rows stay comparable. The old values are kept in
results/experiments_before_audit.csv.

Run:  python tools/rescore_test.py
"""
import csv, shutil, sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402
from dataset import FoodDataset, eval_transform, load_rows  # noqa: E402
from metrics import confusion_matrix, scores, plot_confusion  # noqa: E402
from models import build_model  # noqa: E402

backup = C.RESULTS_DIR / "experiments_before_audit.csv"
if not backup.exists():
    shutil.copy(C.EXPERIMENTS_CSV, backup)

with open(C.EXPERIMENTS_CSV, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fields, rows = reader.fieldnames, list(reader)

test_rows = load_rows("test")
k = len(C.CLASSES)
y_true = [C.CLASSES.index(r["class"]) for r in test_rows]
print(f"test set: {len(test_rows)} images")

for row in rows:
    if not row["model_file"]:  # baseline: most frequent training class
        train = load_rows("train", row["data_version"])
        top = C.CLASSES.index(Counter(r["class"] for r in train).most_common(1)[0][0])
        s = scores(confusion_matrix(y_true, [top] * len(y_true), k))
    else:
        ckpt = torch.load(C.MODELS_DIR / row["model_file"], map_location="cpu")
        model = build_model(ckpt["model"], k)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        dl = DataLoader(FoodDataset(test_rows, eval_transform(ckpt["mean"], ckpt["std"])), batch_size=64)
        preds = []
        with torch.no_grad():
            for x, _ in dl:
                preds.extend(model(x).argmax(1).tolist())
        cm = confusion_matrix(y_true, preds, k)
        s = scores(cm)
        name = Path(row["model_file"]).stem
        plot_confusion(cm, C.CLASSES, C.RESULTS_DIR / f"cm_{name}.png",
                       f"{name}  acc={s['accuracy']:.2f}  F1={s['macro_f1']:.2f}")
    print(f"#{row['id']}: acc {row['test_accuracy']} -> {s['accuracy']:.4f}   "
          f"F1 {row['test_macro_f1']} -> {s['macro_f1']:.4f}")
    row["test_accuracy"], row["test_macro_f1"] = round(s["accuracy"], 4), round(s["macro_f1"], 4)

with open(C.EXPERIMENTS_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(f"updated {C.EXPERIMENTS_CSV}")
