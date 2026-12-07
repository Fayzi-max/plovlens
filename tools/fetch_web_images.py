"""Collect openly licensed (Creative Commons / public domain) dish photos from the web.

Sources: Openverse (api.openverse.org, includes CC-licensed Flickr photos) and
Wikimedia Commons. Every downloaded image is logged with its source page,
author and licence in data/web_sources.csv (required for attribution and for
honest disclosure in the report).

Stage 1 - search (metadata only):   python tools/fetch_web_images.py search
Stage 2 - download thumbnails:      python tools/fetch_web_images.py download

Files are saved as data/raw/<dish>/<dish>_web_p<NN>_<k>.jpg where p<NN> is one
number per AUTHOR within a dish. split.py keeps a "plate" together, so all photos
by one photographer stay in the same split (they are often near-duplicates).
"""
import csv
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAND_DIR = ROOT / "data" / "web_candidates"
RAW_DIR = ROOT / "data" / "raw"
SOURCES_CSV = ROOT / "data" / "web_sources.csv"
UA = "PlovLensStudentProject/0.1 (university course project; image dataset)"

# dish -> (search queries, words one of which must appear in title/tags for Commons hits)
DISHES = {
    "plov": (["plov", "uzbek plov", "osh plov", "uzbek pilaf"], ["plov", "pilaf", "palov", "osh"]),
    "samsa": (["samsa", "somsa", "uzbek samsa"], ["samsa", "somsa", "samosa uzbek"]),
    "lagman": (["lagman", "laghman", "uzbek lagman", "lagman noodles", "laghman noodles", "uyghur laghman", "lagmon"], ["lagman", "laghman", "lag'mon", "lagmon"]),
    "shashlik": (["shashlik", "uzbek shashlik", "uzbek kebab"], ["shashlik", "shashlyk", "kebab", "kabob"]),
    "manti": (["manti", "uzbek manti", "manti dumplings", "manty dumplings", "kazakh manti", "steamed manti"], ["manti", "manty", "monti"]),
    "shurpa": (["shurpa", "shorpa", "uzbek soup"], ["shurpa", "shorpa", "shorva", "sorpa"]),
    "chuchvara": (["chuchvara", "tushbera"], ["chuchvara", "chuchpara", "tushbera"]),
    "norin": (["norin", "naryn noodles", "naryn dish"], ["norin", "naryn"]),
    "dimlama": (["dimlama", "dimlyama"], ["dimlama", "dimlyama", "bosma"]),
    "kazan_kabob": (["kazan kabob", "qozon kabob", "kazan kebab"], ["kazan", "qozon"]),
    "non": (["uzbek bread", "uzbek non", "lepyoshka", "tandoor bread uzbek"], ["non", "bread", "lepyoshka", "nan"]),
    "achichuk": (["achichuk", "shakarob"], ["achichuk", "achchiq", "shakarob"]),
    "mastava": (["mastava"], ["mastava"]),
    "sumalak": (["sumalak", "sumalyak"], ["sumalak", "sumalyak", "sumanak"]),
    "halva": (["uzbek halva", "halva bazaar"], ["halva", "halwa"]),
    "chak_chak": (["chak-chak", "chak chak"], ["chak"]),
}


def get_json(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # rate limit or network hiccup -> back off
            wait = 5 * (i + 1) * (3 if "429" in str(e) else 1)
            print(f"    retry in {wait}s ({e})")
            time.sleep(wait)
    return None


def strip_html(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def search_openverse(query, max_pages=8):
    out = []
    for page in range(1, max_pages + 1):
        q = urllib.parse.urlencode({"q": query, "page_size": 20, "page": page})
        data = get_json(f"https://api.openverse.org/v1/images/?{q}")
        time.sleep(1.5)
        if not data or not data.get("results"):
            break
        for r in data["results"]:
            out.append({
                "source": "openverse/" + (r.get("source") or ""),
                "id": "ov_" + r["id"],
                "title": r.get("title") or "",
                "tags": " ".join(t.get("name", "") for t in (r.get("tags") or [])),
                "creator": r.get("creator") or "unknown",
                "license": f"CC {r.get('license', '').upper()} {r.get('license_version') or ''}".strip(),
                "page_url": r.get("foreign_landing_url") or "",
                "download_url": f"https://api.openverse.org/v1/images/{r['id']}/thumb/",
                "width": r.get("width") or 0,
                "query": query,
            })
        if page >= (data.get("page_count") or 0):
            break
    return out


def search_commons(query, keywords):
    q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query, "srnamespace": 6,
                                "srlimit": 500, "format": "json"})
    data = get_json(f"https://commons.wikimedia.org/w/api.php?{q}")
    time.sleep(1)
    titles = [h["title"] for h in (data or {}).get("query", {}).get("search", [])]
    titles = [t for t in titles if any(k in t.lower() for k in keywords)
              and t.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    out = []
    for i in range(0, len(titles), 50):
        q = urllib.parse.urlencode({"action": "query", "titles": "|".join(titles[i:i + 50]), "prop": "imageinfo",
                                    "iiprop": "url|extmetadata|size|mime", "iiurlwidth": 640, "format": "json"})
        data = get_json(f"https://commons.wikimedia.org/w/api.php?{q}")
        time.sleep(1)
        for p in (data or {}).get("query", {}).get("pages", {}).values():
            ii = (p.get("imageinfo") or [{}])[0]
            meta = ii.get("extmetadata", {})
            lic = strip_html(meta.get("LicenseShortName", {}).get("value", ""))
            if not ii.get("thumburl") or not lic:
                continue
            out.append({
                "source": "wikimedia_commons",
                "id": "wc_" + str(p.get("pageid")),
                "title": p.get("title", ""),
                "tags": strip_html(meta.get("Categories", {}).get("value", "")),
                "creator": strip_html(meta.get("Artist", {}).get("value", "")) or "unknown",
                "license": lic,
                "page_url": ii.get("descriptionurl", ""),
                "download_url": ii["thumburl"],
                "width": ii.get("width") or 0,
                "query": query,
            })
    return out


def cmd_search(dishes):
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    for dish in dishes:
        queries, keywords = DISHES[dish]
        found = {}
        for q in queries:
            for r in search_openverse(q) + search_commons(q, keywords):
                found.setdefault(r["id"], r)
        cands = [r for r in found.values() if r["width"] == 0 or r["width"] >= 300]
        (CAND_DIR / f"{dish}.json").write_text(json.dumps(cands, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{dish:<12} {len(cands)} candidates", flush=True)


def cmd_download(dishes, limit):
    from PIL import Image  # verify that every download really is an image

    done = {}
    if SOURCES_CSV.exists():
        with open(SOURCES_CSV, encoding="utf-8") as f:
            done = {r["id"]: r for r in csv.DictReader(f)}
    fields = ["file", "dish", "id", "source", "title", "creator", "license", "page_url"]
    for dish in dishes:
        path = CAND_DIR / f"{dish}.json"
        if not path.exists():
            continue
        cands = json.loads(path.read_text(encoding="utf-8"))[:limit]
        out_dir = RAW_DIR / dish
        out_dir.mkdir(parents=True, exist_ok=True)
        creators = {}
        for r in done.values():
            if r["dish"] == dish:
                creators.setdefault(r["creator"], len(creators) + 1)
        n_ok = 0
        for r in cands:
            if r["id"] in done:
                continue
            plate = creators.setdefault(r["creator"], len(creators) + 1)
            k = sum(1 for d in done.values() if d["dish"] == dish and d["creator"] == r["creator"]) + 1
            fname = f"{dish}_web_p{plate:03d}_{k:02d}.jpg"
            try:
                req = urllib.request.Request(r["download_url"], headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    blob = resp.read()
                tmp = out_dir / (fname + ".part")
                tmp.write_bytes(blob)
                with Image.open(tmp) as im:
                    im.convert("RGB").save(out_dir / fname, quality=92)
                tmp.unlink()
            except Exception as e:
                print(f"    skip {r['id']}: {e}")
                (out_dir / (fname + ".part")).unlink(missing_ok=True)
                time.sleep(1)
                continue
            done[r["id"]] = {"file": f"{dish}/{fname}", "dish": dish, **{f: r[f] for f in fields[2:]}}
            n_ok += 1
            time.sleep(0.4)
        with open(SOURCES_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(done.values())
        print(f"{dish:<12} downloaded {n_ok} new images", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("search", "download"):
        sys.exit(__doc__)
    picked = [d for d in sys.argv[2:] if not d.startswith("--")] or list(DISHES)
    lim = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--limit=")), 400)
    {"search": lambda: cmd_search(picked), "download": lambda: cmd_download(picked, lim)}[sys.argv[1]]()
