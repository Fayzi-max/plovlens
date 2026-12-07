"""Make numbered thumbnail grids of one dish folder, for checking labels by eye.

Run:  python tools/contact_sheet.py plov OUT_DIR
Each tile shows the image's position in the sorted file list, so wrong images
can be removed with:  python tools/contact_sheet.py plov --remove 3 17 42
(removed files are logged in data/removed_by_review.csv)
"""
import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
LOG = ROOT / "data" / "removed_by_review.csv"
TILE, COLS, ROWS = 150, 8, 6


def files_of(dish):
    return sorted(p for p in (RAW / dish).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def sheets(dish, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = files_of(dish)
    per = COLS * ROWS
    for s in range(0, len(files), per):
        sheet = Image.new("RGB", (COLS * TILE, ROWS * TILE), "white")
        d = ImageDraw.Draw(sheet)
        for i, p in enumerate(files[s:s + per]):
            try:
                im = Image.open(p).convert("RGB")
                im.thumbnail((TILE - 4, TILE - 4))
            except Exception:
                continue
            x, y = (i % COLS) * TILE, (i // COLS) * TILE
            sheet.paste(im, (x + 2, y + 2))
            d.rectangle([x + 2, y + 2, x + 34, y + 18], fill="black")
            d.text((x + 5, y + 4), str(s + i), fill="yellow")
        out = out_dir / f"{dish}_{s // per:02d}.jpg"
        sheet.save(out, quality=80)
        print(out)
    print(f"{dish}: {len(files)} images")


def remove(dish, idx, reason="wrong dish / not food"):
    files = files_of(dish)
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["file", "reason"])
        for i in sorted(set(idx), reverse=True):
            p = files[i]
            w.writerow([f"{dish}/{p.name}", reason])
            p.unlink()
    print(f"{dish}: removed {len(set(idx))}, {len(files) - len(set(idx))} left")


if __name__ == "__main__":
    dish = sys.argv[1]
    if "--remove" in sys.argv:
        remove(dish, [int(a) for a in sys.argv[sys.argv.index("--remove") + 1:]])
    else:
        sheets(dish, sys.argv[2])
