"""PlovLens web app: upload a photo of an Uzbek dish, get its name + confidence.

The trained model is LOADED from models/*.pt - nothing is trained here.
Colours and fonts come from .streamlit/config.toml (same palette as the slides).

Run:  streamlit run app/app.py
"""
import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dataset import preprocess_pil  # noqa: E402  (same preprocessing as training)
from models import build_model      # noqa: E402

MODELS_DIR = ROOT / "models"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
CONFIDENCE_THRESHOLD = 0.50   # below this we say "not sure" instead of guessing

DISH_INFO = {
    "plov": "Rice cooked with meat, carrots and onions - the national dish of Uzbekistan.",
    "samsa": "Baked pastry filled with meat and onion, cooked in a tandoor.",
    "lagman": "Hand-pulled noodles with meat and vegetables, in a broth or stir-fried.",
    "manti": "Large steamed dumplings filled with minced meat and onion.",
    "shashlik": "Skewers of marinated meat grilled over charcoal.",
    "chuchvara": "Small boiled dumplings, often served in broth or with yogurt.",
    "dimlama": "Slow-stewed meat with potatoes, cabbage and other vegetables.",
    "shurpa": "Hearty soup of meat, potatoes, carrots and chickpeas.",
    "non": "Round tandoor flatbread, served with every meal.",
    "achichuk": "Fresh salad of tomatoes, onions and hot pepper.",
    "norin": "Thin hand-cut noodles mixed with finely sliced boiled horse meat or beef, served cold.",
    "kazan_kabob": "Meat and potatoes fried together in a kazan (cauldron) until golden.",
    "sumalak": "Sweet, slow-cooked paste of sprouted wheat, made for the Navruz spring festival.",
    "halva": "Dense sweet made from sugar, flour or sesame, sold at every bazaar.",
    "chak_chak": "Fried dough pieces bound together with honey - a festive sweet.",
    "mastava": "Rice soup with meat and vegetables, often served with sour cream.",
}


# Typical energy per 100 g of the cooked dish (kcal), as a range. This is a lookup AFTER
# classification, not something the CNN measures: a photo has no portion size.
# Source: health-diet.ru calorie search (top 10 listings per dish, checked 2026-12-09).
# Listings above 2.5x the median were dropped as per-portion values; the range is the
# middle half (25th-75th percentile) of the rest. No reliable listing was found for norin.
CALORIES_PER_100G = {
    "plov": (150, 205),
    "samsa": (265, 300),
    "lagman": (100, 170),
    "manti": (230, 240),
    "shashlik": (180, 265),
    "non": (245, 280),
    "shurpa": (65, 110),
    "chuchvara": (170, 255),
    "achichuk": (45, 100),
}


def pretty(name: str) -> str:
    return name.replace("_", " ").title()


st.set_page_config(page_title="PlovLens - Uzbek food recognition", page_icon="🍚", layout="centered")


@st.cache_resource
def load_model(path: str):
    ckpt = torch.load(path, map_location="cpu")
    model = build_model(ckpt["model"], len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def available_models():
    files = sorted(MODELS_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    best = MODELS_DIR / "best.pt"
    if best in files:  # the team's chosen model goes first
        files.remove(best)
        files.insert(0, best)
    return files


# ---------- header ----------
st.title("PlovLens", icon="🍚")
st.markdown("#### Snap a dish, get its name.")
with st.container(horizontal=True, gap="small"):
    st.badge("10 Uzbek dishes", icon=":material/restaurant:", color="orange")
    st.badge("CNN trained from scratch", icon=":material/neurology:", color="blue")
    st.badge("No pretrained weights", icon=":material/verified:", color="green")

models = available_models()
if not models:
    st.error("No trained model found in `models/`. Train one first: `python src/train.py --model deep`")
    st.stop()

# ---------- sidebar: model + how it works ----------
with st.sidebar:
    st.subheader("Model", icon=":material/memory:")
    choice = st.selectbox("Saved model", models, format_func=lambda p: p.name)
    model, ckpt = load_model(str(choice))
    n_params = sum(p.numel() for p in model.parameters())
    with st.container(horizontal=True):
        st.metric("Validation F1", f"{ckpt.get('val_macro_f1', 0):.2f}", border=True)
        st.metric("Parameters", f"{n_params / 1e6:.2f}M" if n_params >= 1e6 else f"{n_params / 1e3:.0f}K",
                  border=True)
    st.caption(f"Architecture: **{ckpt['model']}** CNN · input {ckpt['img_size']} px")

    st.subheader("How it works", icon=":material/route:")
    st.markdown(
        "1. Your photo is centre-cropped and resized to 128 px\n"
        "2. Our CNN scores it against the 10 dishes\n"
        f"3. Below {CONFIDENCE_THRESHOLD:.0%} confidence it says *not sure* instead of guessing"
    )
    st.space("medium")
    st.caption("Team Gradient Descenders · IUT AI course, Fall 2026")

# ---------- input ----------
with st.container(border=True):
    st.subheader("Upload a photo", icon=":material/add_a_photo:")
    uploaded = st.file_uploader("Photo of a dish", type=["jpg", "jpeg", "png", "webp", "bmp"],
                                label_visibility="collapsed")
    # camera is opt-in so the browser does not ask for camera permission on every page load
    snapped = st.camera_input("Take a photo") if st.toggle("Use camera instead") else None
source = snapped or uploaded

# ---------- empty state: the dishes it knows ----------
if source is None:
    st.subheader("Dishes PlovLens knows", icon=":material/menu_book:")
    with st.grid(5, min_column_width=100, gap="small"):
        for dish in ckpt["classes"]:
            thumb = ASSETS_DIR / f"{dish}.jpg"
            if thumb.exists():
                st.image(str(thumb), caption=pretty(dish), width="stretch", alt=f"Example photo of {pretty(dish)}")
            else:
                st.markdown(f"**{pretty(dish)}**")
    st.stop()

# ---------- prediction ----------
try:
    img = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
except (UnidentifiedImageError, OSError):
    st.error("This file could not be read as an image. Please upload a JPG or PNG photo.")
    st.stop()
if min(img.size) < 32:
    st.error("This image is too small to recognise. Please use a larger photo.")
    st.stop()

with torch.no_grad():
    x = preprocess_pil(img, ckpt["mean"], ckpt["std"], ckpt["img_size"])
    probs = torch.softmax(model(x), dim=1)[0]
top = torch.topk(probs, k=min(3, len(probs)))
classes = ckpt["classes"]
best_name, best_p = classes[top.indices[0]], float(top.values[0])

st.subheader("Result", icon=":material/insights:")
col1, col2 = st.columns([1, 1], gap="medium", border=True, vertical_alignment="center")
with col1:
    st.image(img, width="stretch", alt="The uploaded photo")
with col2:
    if best_p >= CONFIDENCE_THRESHOLD:
        st.success(DISH_INFO.get(best_name, ""), title=pretty(best_name), icon=":material/check_circle:")
        kcal = CALORIES_PER_100G.get(best_name)
        with st.container(horizontal=True):
            st.metric("Confidence", f"{best_p:.0%}", border=True)
            st.metric("Calories per 100 g", f"{kcal[0]}–{kcal[1]} kcal" if kcal else "n/a", border=True,
                      help="Typical range for this dish from published nutrition listings. "
                           "Not measured from your photo: the real value depends on the recipe and portion.")
        if not kcal:
            st.caption(f"We found no reliable calorie data for {pretty(best_name).lower()}.")
    else:
        st.warning(f"Best guess: **{pretty(best_name)}** ({best_p:.0%}). "
                   "This may not be one of the dishes PlovLens knows, or the photo is unclear.",
                   title="Not sure", icon=":material/help:")
    st.markdown("**Top predictions**")
    for i, p in zip(top.indices.tolist(), top.values.tolist()):
        st.progress(float(p), text=f"{pretty(classes[i])} - {p:.0%}")
