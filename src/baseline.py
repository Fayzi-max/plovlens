"""Experiment 0 - Majority-class baseline.

Always predicts the dish that is most common in the training set. Any real
model must beat this number, otherwise it has learned nothing useful.

Run:  python src/baseline.py --data-version v1
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from dataset import load_rows
from metrics import confusion_matrix, log_experiment, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-version", default=None, help="use train images up to this version (v1, v2...)")
    args = ap.parse_args()

    train = load_rows("train", args.data_version)
    test = load_rows("test")
    majority = Counter(r["class"] for r in train).most_common(1)[0][0]
    k = len(C.CLASSES)
    y_true = [C.CLASSES.index(r["class"]) for r in test]
    y_pred = [C.CLASSES.index(majority)] * len(test)
    s = scores(confusion_matrix(y_true, y_pred, k))

    exp_id = log_experiment({
        "approach": "Baseline (most frequent class)",
        "what_changed": f"always predicts '{majority}'",
        "data_version": args.data_version or "all",
        "n_train": len(train),
        "test_accuracy": round(s["accuracy"], 4),
        "test_macro_f1": round(s["macro_f1"], 4),
    })
    print(f"Majority class: {majority}")
    print(f"Test accuracy {s['accuracy']:.3f}   macro F1 {s['macro_f1']:.3f}   (logged as experiment #{exp_id})")


if __name__ == "__main__":
    main()
