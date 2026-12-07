"""Keep only candidates whose title/tags look like FOOD (removes cities, people, insects...).

Run after `fetch_web_images.py search`:  python tools/filter_candidates.py
Writes data/web_candidates/<dish>.json back in place (the original is kept as <dish>.all.json).
"""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_web_images import CAND_DIR, DISHES

FOOD = re.compile(r"\b(food|dish|cuisine|uzbek|uzbekistan|tashkent|samarkand|bukhara|khiva|fergana|dinner|lunch|"
                  r"restaurant|meal|soup|noodles?|dumplings?|rice|meat|lamb|mutton|beef|bread|bazaa?r|market|eat|"
                  r"eating|plate|cooking|cook|kitchen|tasty|delicious|recipe|cafe|chaikhana|choyxona|oshxona|"
                  r"kebab|grill|bbq|barbecue|pilaf|pastry|baked|tandoor|tandir|navruz|navro'?z|nowruz|dessert|"
                  r"sweet|honey|central asian?|kazakh|kyrgyz|tajik|turkish)\b", re.I)
NOISE = re.compile(r"mantis|temple|utah|la ?sal|national forest|province|afghan|\bprt\b|citadel|kala|school|"
                   r"railway|refinery|\bwat\b|portrait|grupport|herbert|per norin|soldier|army|marine|"
                   r"airmen|sanpete|map|aerial|mosque|museum|panoramio|church|insect", re.I)

for dish in DISHES:
    path = CAND_DIR / f"{dish}.json"
    if not path.exists():
        continue
    allp = CAND_DIR / f"{dish}.all.json"
    if not allp.exists():
        allp.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    cands = json.loads(allp.read_text(encoding="utf-8"))
    keys = DISHES[dish][1]
    kept = []
    for c in cands:
        text = f"{c['title']} {c['tags']}"
        low = text.lower()
        if NOISE.search(text) or not any(k in low for k in keys):
            continue
        if FOOD.search(text) or dish in ("plov", "samsa", "sumalak", "chuchvara", "dimlama", "achichuk"):
            kept.append(c)
    path.write_text(json.dumps(kept, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{dish:<12} {len(cands):>4} -> {len(kept):>4}   authors {len({c['creator'] for c in kept})}")
