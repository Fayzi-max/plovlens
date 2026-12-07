"""Step 1 - Clean the raw photos.

For every image in data/raw/<dish>/ this script:
  1. drops files that cannot be opened (corrupted / not an image)
  2. fixes phone rotation (EXIF) and converts to RGB
  3. drops images that are too small
  4. drops images that are too blurry (variance of the Laplacian)
  5. drops near-duplicates (our own difference-hash, "dHash")
  6. resizes the rest (short side -> SAVE_SIZE, centre crop to a square)
     and saves them to data/processed/<dish>/

It writes results/cleaning_report.csv (one row per image, with the reason
it was kept or dropped) and results/cleaning_examples.png (before/after
examples for the slides).

Run:  python src/clean.py
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def dhash(img: Image.Image, size: int = 8) -> int:
    """Difference hash: shrink to (size+1) x size, compare neighbouring pixels.
    Similar-looking images get hashes that differ in only a few bits."""
    small = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    px = np.asarray(small, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def blur_score(img: Image.Image) -> float:
    """Variance of the Laplacian. Sharp images have strong edges -> high variance."""
    g = img.convert("L")
    g = g.resize((256, int(256 * g.height / g.width)) if g.width > 256 else g.size)
    a = np.asarray(g, dtype=np.float32)
    lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
    return float(lap.var())


def square_resize(img: Image.Image, size: int) -> Image.Image:
    """Resize short side to `size`, then centre-crop to size x size."""
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def make_examples_figure(examples, out_path):
    """examples: list of (title, PIL image). Saves a grid for the slides."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not examples:
        return
    n = len(examples)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    axes = np.atleast_1d(axes).flatten()
    for ax in axes:
        ax.axis("off")
    for ax, (title, im) in zip(axes, examples):
        ax.imshow(im)
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    seen_hashes = []          # (hash, path) of every kept image, across all classes
    examples = {}             # reason -> (title, image) - one example per reason
    before_after = []

    unknown = [d.name for d in C.RAW_DIR.iterdir() if d.is_dir() and d.name not in C.CLASSES] \
        if C.RAW_DIR.exists() else []
    if unknown:
        print(f"WARNING: folders not in config.CLASSES are ignored: {unknown}")

    for dish in C.CLASSES:
        src_dir = C.RAW_DIR / dish
        dst_dir = C.PROCESSED_DIR / dish
        dst_dir.mkdir(parents=True, exist_ok=True)
        if not src_dir.exists():
            continue
        for path in sorted(src_dir.iterdir()):
            if path.suffix.lower() not in IMG_EXT:
                continue
            rel = path.relative_to(C.RAW_DIR).as_posix()
            row = {"file": rel, "class": dish, "status": "kept", "reason": "", "blur": "", "w": "", "h": ""}
            try:
                img = Image.open(path)
                img = ImageOps.exif_transpose(img).convert("RGB")
            except Exception:
                row.update(status="dropped", reason="corrupted")
                rows.append(row)
                continue

            row["w"], row["h"] = img.size
            score = blur_score(img)
            row["blur"] = round(score, 1)

            reason = ""
            if min(img.size) < C.MIN_SIDE:
                reason = "too_small"
            elif score < C.BLUR_THRESHOLD:
                reason = "blurry"
            else:
                h = dhash(img)
                dup = next((p for hh, p in seen_hashes if hamming(h, hh) <= C.HASH_DISTANCE), None)
                if dup:
                    reason = f"duplicate_of:{dup}"
                else:
                    seen_hashes.append((h, rel))

            if reason:
                row.update(status="dropped", reason=reason)
                key = reason.split(":")[0]
                if key not in examples:
                    examples[key] = (f"DROPPED ({key})\n{path.name}", img.copy())
            else:
                out = square_resize(img, C.SAVE_SIZE)
                out.save(dst_dir / (path.stem + ".jpg"), quality=95)
                if len(before_after) < 2:
                    before_after.append((f"BEFORE {img.size[0]}x{img.size[1]}\n{path.name}", img.copy()))
                    before_after.append((f"AFTER {C.SAVE_SIZE}x{C.SAVE_SIZE}", out))
            rows.append(row)

    # remove processed files whose raw image was deleted or is now dropped
    kept = {Path(r["file"]).with_suffix(".jpg").as_posix() for r in rows if r["status"] == "kept"}
    for p in C.PROCESSED_DIR.rglob("*.jpg"):
        if p.relative_to(C.PROCESSED_DIR).as_posix() not in kept:
            p.unlink()

    report = C.RESULTS_DIR / "cleaning_report.csv"
    with open(report, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["file"])
        w.writeheader()
        w.writerows(rows)

    make_examples_figure(before_after + list(examples.values()), C.RESULTS_DIR / "cleaning_examples.png")

    # summary
    kept_per_class = Counter(r["class"] for r in rows if r["status"] == "kept")
    reasons = Counter(r["reason"].split(":")[0] for r in rows if r["status"] == "dropped")
    print(f"Raw images: {len(rows)}   kept: {sum(kept_per_class.values())}   dropped: {sum(reasons.values())}")
    for k, v in reasons.items():
        print(f"  dropped {k}: {v}")
    print("Kept per class:")
    for dish in C.CLASSES:
        print(f"  {dish:<12} {kept_per_class.get(dish, 0)}")
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
