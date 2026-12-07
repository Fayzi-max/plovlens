"""Download a sample of the Central Asian Food Dataset (CAFD) into data/raw/.

CAFD: Karabay, Bolatov, Varol, Chan (2023), "A Central Asian Food Dataset for
Personalized Dietary Interventions", Nutrients 15(7):1728. Licence CC BY-NC 4.0.
https://huggingface.co/datasets/issai/Central_Asian_Food_Dataset

CAFD's own train/val/test folders are ignored: we take a random sample of each
class and split it ourselves with src/split.py. Sub-classes are merged into our
dish names (e.g. lagman-fried + lagman-w-soup + lagman-wo-soup -> lagman).

Each dish's sample is shuffled with a fixed seed and cut into two parts, so the
dataset can grow in two steps (part 1 -> data v1, part 2 -> data v2):
    python tools/fetch_cafd.py --part 1
    python tools/fetch_cafd.py --part 2
Files are saved as <dish>_cafd_p<NNNN>_01.jpg (every CAFD image is its own "plate")
and listed with their CAFD path in data/cafd_sources.csv.
"""
import argparse
import csv
import io
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SOURCES = ROOT / "data" / "cafd_sources.csv"
REPO = "https://huggingface.co/api/datasets/issai/Central_Asian_Food_Dataset/tree/main/"
FILE = "https://huggingface.co/datasets/issai/Central_Asian_Food_Dataset/resolve/main/"
UA = "PlovLensStudentProject/0.1 (university course project)"
MAX_SIDE = 640

# our dish -> CAFD class folders
MAPPING = {
    "plov": ["plov"],
    "samsa": ["samsa"],
    "manti": ["manty"],
    "lagman": ["lagman-w-soup", "lagman-wo-soup", "lagman-fried"],
    "shashlik": ["shashlyk-kuskovoi", "shashlyk-minced-meat", "shashlyk-chicken"],
    "non": ["taba-nan", "kattama-nan"],
    "norin": ["naryn"],
    "shurpa": ["shorpa"],
    "chuchvara": ["tushpara-w-soup", "tushpara-wo-soup"],
    "achichuk": ["achichuk"],
}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read(), r.headers
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def list_folder(path):
    files, url = [], REPO + path
    while url:
        body, headers = get(url)
        files += [x["path"] for x in json.loads(body) if x["type"] == "file"
                  and x["path"].lower().endswith((".jpg", ".jpeg", ".png"))]
        link = headers.get("Link", "")
        url = link.split(";")[0].strip("<>") if 'rel="next"' in link else None
    return files


def sample(dish, per_dish, rng):
    """Equal share from each sub-class (as far as it has images), CAFD splits pooled."""
    pools = []
    for cls in MAPPING[dish]:
        pool = [f for sp in ("train", "val", "test") for f in list_folder(f"{sp}/{cls}")]
        rng.shuffle(pool)
        pools.append(pool)
    chosen = []
    while len(chosen) < per_dish and any(pools):
        for pool in pools:
            if pool and len(chosen) < per_dish:
                chosen.append(pool.pop())
    rng.shuffle(chosen)
    return chosen


def fetch(job):
    src, out = job
    try:
        body, _ = get(FILE + src)
        im = Image.open(io.BytesIO(body)).convert("RGB")  # verifies it is an image
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        im.save(out, quality=90)
        return True
    except Exception as e:
        print(f"    skip {src}: {e}", flush=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, choices=[1, 2], required=True)
    ap.add_argument("--per-dish", type=int, default=250)
    ap.add_argument("--dishes", nargs="*", default=list(MAPPING))
    args = ap.parse_args()

    done = {}
    if SOURCES.exists():
        with open(SOURCES, encoding="utf-8") as f:
            done = {r["file"]: r for r in csv.DictReader(f)}

    for dish in args.dishes:
        rng = random.Random(f"plovlens-{dish}")  # same sample every run
        chosen = sample(dish, args.per_dish, rng)
        half = len(chosen) // 2
        part = chosen[:half] if args.part == 1 else chosen[half:]
        offset = 0 if args.part == 1 else half
        out_dir = RAW_DIR / dish
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        for i, src in enumerate(part, start=offset + 1):
            name = f"{dish}_cafd_p{i:04d}_01.jpg"
            if f"{dish}/{name}" in done and (out_dir / name).exists():
                continue
            jobs.append((src, out_dir / name))
        with ThreadPoolExecutor(6) as ex:
            ok = list(ex.map(fetch, jobs))
        for (src, out), good in zip(jobs, ok):
            if good:
                done[f"{dish}/{out.name}"] = {"file": f"{dish}/{out.name}", "cafd_path": src,
                                              "part": args.part}
        print(f"{dish:<10} part {args.part}: {sum(ok)} downloaded ({len(part)} in part)", flush=True)

        with open(SOURCES, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["file", "cafd_path", "part"])
            w.writeheader()
            w.writerows(done.values())


if __name__ == "__main__":
    sys.exit(main())
