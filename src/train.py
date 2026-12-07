"""Step 3 - Train a CNN, pick the best epoch on validation, score it on the test set.

Every run appends one row to results/experiments.csv, so the comparison table
for the slides builds itself. All runs use the same fixed test set.

Examples:
  python src/train.py --model simple --no-aug --data-version v1 --note "Model A, no augmentation"
  python src/train.py --model simple --data-version v1 --note "Model A + augmentation"
  python src/train.py --model deep   --data-version v1 --note "Model B + augmentation"
  python src/train.py --model deep   --data-version v2 --note "Model B + more collected data"
  python src/train.py --model deep   --lr 3e-4 --note "Model B, lower learning rate"
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from dataset import FoodDataset, eval_transform, load_rows, mean_std, train_transform
from metrics import confusion_matrix, log_experiment, plot_confusion, scores
from models import build_model, count_params


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.extend(model(x.to(device)).argmax(1).cpu().tolist())
        ys.extend(y.tolist())
    return ys, ps


def plot_curves(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = range(1, len(history["loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
    a1.plot(ep, history["loss"], label="train loss")
    a1.set_xlabel("epoch"); a1.legend()
    a2.plot(ep, history["train_acc"], label="train acc")
    a2.plot(ep, history["val_acc"], label="val acc")
    a2.plot(ep, history["val_f1"], label="val macro F1")
    a2.set_xlabel("epoch"); a2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["simple", "deep"], default="simple")
    ap.add_argument("--no-aug", action="store_true", help="turn data augmentation off")
    ap.add_argument("--data-version", default=None, help="train on images up to this version (v1, v2...)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=8, help="stop if val F1 does not improve for N epochs")
    ap.add_argument("--note", default="", help="what changed in this run (goes in the comparison table)")
    ap.add_argument("--name", default=None, help="file name for the saved model")
    args = ap.parse_args()

    set_seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    augment = not args.no_aug
    name = args.name or f"{args.model}_{'aug' if augment else 'noaug'}_{args.data_version or 'all'}_lr{args.lr:g}"

    train_rows = load_rows("train", args.data_version)
    val_rows = load_rows("val", args.data_version)
    test_rows = load_rows("test")
    if not train_rows or not val_rows or not test_rows:
        sys.exit(f"Need images in every split (train={len(train_rows)}, val={len(val_rows)}, "
                 f"test={len(test_rows)}). Collect more photos or check data/splits.csv.")

    mean, std = mean_std(train_rows)
    train_ds = FoodDataset(train_rows, train_transform(mean, std, augment))
    val_ds = FoodDataset(val_rows, eval_transform(mean, std))
    test_ds = FoodDataset(test_rows, eval_transform(mean, std))
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=64)
    test_dl = DataLoader(test_ds, batch_size=64)

    k = len(C.CLASSES)
    model = build_model(args.model, k).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    print(f"{name}: {count_params(model):,} parameters | train {len(train_ds)} | val {len(val_ds)} | "
          f"test {len(test_ds)} | device {device}")
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = C.MODELS_DIR / f"{name}.pt"

    history = {"loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, correct, seen = 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        sched.step()

        vy, vp = predict(model, val_dl, device)
        vs = scores(confusion_matrix(vy, vp, k))
        history["loss"].append(total_loss / seen)
        history["train_acc"].append(correct / seen)
        history["val_acc"].append(vs["accuracy"])
        history["val_f1"].append(vs["macro_f1"])
        print(f"epoch {epoch:3d}  loss {total_loss / seen:.3f}  train acc {correct / seen:.3f}  "
              f"val acc {vs['accuracy']:.3f}  val F1 {vs['macro_f1']:.3f}")

        if vs["macro_f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = vs["macro_f1"], epoch, 0
            torch.save({
                "model": args.model, "state_dict": model.state_dict(), "classes": C.CLASSES,
                "img_size": C.IMG_SIZE, "mean": mean, "std": std, "epoch": epoch,
                "val_macro_f1": best_f1, "args": vars(args),
            }, ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stop: no val improvement for {args.patience} epochs")
                break
    train_seconds = time.time() - t0

    # final score on the test set using the best checkpoint
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    ty, tp = predict(model, test_dl, device)
    cm = confusion_matrix(ty, tp, k)
    ts = scores(cm)
    plot_confusion(cm, C.CLASSES, C.RESULTS_DIR / f"cm_{name}.png",
                   f"{name}  acc={ts['accuracy']:.2f}  F1={ts['macro_f1']:.2f}")
    plot_curves(history, C.RESULTS_DIR / f"curve_{name}.png")

    approach = {"simple": "Model A: simple CNN (own)", "deep": "Model B: deeper CNN (own)"}[args.model]
    exp_id = log_experiment({
        "approach": approach,
        "what_changed": args.note or ("augmentation" if augment else "no augmentation"),
        "data_version": args.data_version or "all",
        "n_train": len(train_ds),
        "augmentation": "yes" if augment else "no",
        "epochs": f"{best_epoch}/{len(history['loss'])}",
        "lr": args.lr,
        "params": count_params(model),
        "val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(ts["accuracy"], 4),
        "test_macro_f1": round(ts["macro_f1"], 4),
        "train_seconds": round(train_seconds),
        "model_file": ckpt_path.name,
    })

    print(f"\nBest epoch {best_epoch} (val F1 {best_f1:.3f}).  TEST: accuracy {ts['accuracy']:.3f}  "
          f"macro F1 {ts['macro_f1']:.3f}")
    print("Per-class test F1:")
    for c, f in zip(C.CLASSES, ts["per_class_f1"]):
        print(f"  {c:<12} {f:.2f}")
    print(f"Saved model -> {ckpt_path}\nLogged as experiment #{exp_id} in {C.EXPERIMENTS_CSV}")


if __name__ == "__main__":
    main()
