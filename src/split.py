"""Step 2 - Split cleaned images into train / val / test BY PLATE.

Why by plate: we take several photos of the same plate. If photo 1 of a plate
is in train and photo 2 is in test, the test is too easy (the model has seen
that exact plate). So all photos of one plate go to the same split.

Plate id comes from the file name:  <dish>_<member>_p<plate>_<n>.jpg
    e.g. plov_m2_p03_01.jpg  ->  plate id "plov_m2_p03"
Files that do not follow the pattern are treated as their own plate (warning).
Web images (member = "web", e.g. samsa_web_p01_01.jpg) are not put in test,
so the test set contains only our own photos. Pass --web-test to allow them
(needed when the dataset is mostly web images). For web images the "plate" is
the photographer, so one author's photos never sit in both train and test.

Data versions: the FIRST run creates the test set. Later runs (e.g. after more
photos were collected) keep every existing assignment and put new plates into
train/val only, so every experiment is scored on the same test set.

Run:  python src/split.py --version v1      (first batch of photos)
      python src/split.py --version v2      (after adding more photos)
"""
import argparse
import csv
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

PATTERN = re.compile(r"^(?P<dish>[a-z_]+?)_(?P<member>[a-z0-9]+)_(?P<plate>p\d+)_\d+$", re.IGNORECASE)
FIELDS = ["file", "class", "plate", "split", "version"]


def plate_of(stem: str):
    m = PATTERN.match(stem)
    if not m:
        return stem, False, False
    return f"{m['dish']}_{m['member']}_{m['plate']}".lower(), True, m["member"].lower() == "web"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", help="tag for images added in this run (v1, v2, ...)")
    ap.add_argument("--web-test", action="store_true",
                    help="allow web images in the test set (needed while there are no own photos yet)")
    args = ap.parse_args()
    rng = random.Random(C.SEED)

    old = {}
    if C.SPLITS_CSV.exists():
        with open(C.SPLITS_CSV, encoding="utf-8") as f:
            old = {r["file"]: r for r in csv.DictReader(f)}
    first_run = not old
    plate_split = {r["plate"]: r["split"] for r in old.values()}

    rows, bad_names = [], []
    new_plates = defaultdict(lambda: defaultdict(list))  # class -> plate -> [files]
    web_plates = set()
    for dish in C.CLASSES:
        for p in sorted((C.PROCESSED_DIR / dish).glob("*.jpg")):
            rel = p.relative_to(C.PROCESSED_DIR).as_posix()
            if rel in old:
                rows.append(old[rel])
                continue
            plate, ok, is_web = plate_of(p.stem)
            if not ok:
                bad_names.append(rel)
            if is_web and not args.web_test:
                web_plates.add(plate)
            row = {"file": rel, "class": dish, "plate": plate, "split": "", "version": args.version}
            if plate in plate_split:             # plate already assigned earlier
                row["split"] = plate_split[plate]
            else:
                new_plates[dish][plate].append(row)
            rows.append(row)

    # assign new plates
    for dish, plates in new_plates.items():
        names = list(plates)
        rng.shuffle(names)
        total = sum(len(v) for v in plates.values())
        n_test = 0 if not first_run else round(total * C.TEST_RATIO)
        n_val = round(total * C.VAL_RATIO)
        counts = Counter()
        for name in names:
            half = len(plates[name]) / 2  # take a plate only if it brings us closer to the target
            if counts["test"] + half <= n_test and name not in web_plates:
                split = "test"
            elif counts["val"] + half <= n_val:
                split = "val"
            else:
                split = "train"
            counts[split] += len(plates[name])
            for r in plates[name]:
                r["split"] = split

    with open(C.SPLITS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    if bad_names:
        print(f"WARNING: {len(bad_names)} files do not match <dish>_<member>_p<plate>_<n>.jpg "
              f"and were split as single images, e.g. {bad_names[:3]}")
    table = Counter((r["class"], r["split"]) for r in rows)
    print(f"{'class':<12}{'train':>7}{'val':>7}{'test':>7}")
    for dish in C.CLASSES:
        print(f"{dish:<12}" + "".join(f"{table[(dish, s)]:>7}" for s in ("train", "val", "test")))
    print(f"total: {len(rows)} images, {len(set(r['plate'] for r in rows))} plates -> {C.SPLITS_CSV}")
    if not first_run:
        print("(existing test set kept unchanged; new plates went to train/val)")


if __name__ == "__main__":
    main()
