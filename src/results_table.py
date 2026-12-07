"""Print results/experiments.csv as a Markdown table (paste into slides / report / README).

The row with the best test macro F1 is marked as selected.

Run:  python src/results_table.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    if not C.EXPERIMENTS_CSV.exists():
        sys.exit("No experiments yet - run baseline.py / train.py first.")
    with open(C.EXPERIMENTS_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    best = max(rows, key=lambda r: float(r["test_macro_f1"] or 0))
    print("| # | Approach | What changed | Data | Aug | Test accuracy | Test macro F1 | Selected |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        mark = "✔" if r is best else ""
        print(f"| {r['id']} | {r['approach']} | {r['what_changed']} | {r['data_version']} (n={r['n_train']}) "
              f"| {r['augmentation'] or '-'} | {float(r['test_accuracy']):.3f} | {float(r['test_macro_f1']):.3f} | {mark} |")
    print(f"\nBest: experiment #{best['id']} -> models/{best['model_file'] or '(baseline)'}")


if __name__ == "__main__":
    main()
