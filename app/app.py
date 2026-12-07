"""PlovLens web app: upload a photo of an Uzbek dish, get its name + confidence.

The trained model is LOADED from models/*.pt - nothing is trained here.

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

def pretty(name: str) -> str:
    return name.replace("_", " ").title()


st.set_page_config(page_title="PlovLens", page_icon="🍚", layout="centered")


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


st.title("🍚 PlovLens")
st.caption("Uzbek food recognition - a CNN trained from scratch (no pretrained weights) on 10 Uzbek dishes.")

models = available_models()
if not models:
    st.error("No trained model found in `models/`. Train one first: `python src/train.py --model deep`")
    st.stop()

with st.sidebar:
    choice = st.selectbox("Model", models, format_func=lambda p: p.name)
    model, ckpt = load_model(str(choice))
    st.write(f"Architecture: **{ckpt['model']}** CNN")
    st.write(f"Validation macro F1: **{ckpt.get('val_macro_f1', 0):.2f}**")
    st.write("Dishes it knows:")
    st.write(", ".join(pretty(c) for c in ckpt["classes"]))

uploaded = st.file_uploader("Photo of a dish", type=["jpg", "jpeg", "png", "webp", "bmp"])
# camera is opt-in so the browser does not ask for camera permission on every page load
snapped = st.camera_input("Take a photo") if st.toggle("Use camera instead") else None
source = snapped or uploaded

if source is not None:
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

    col1, col2 = st.columns([1, 1])
    col1.image(img, width="stretch")
    with col2:
        if best_p >= CONFIDENCE_THRESHOLD:
            st.success(f"### {pretty(best_name)}")
            st.metric("Confidence", f"{best_p:.0%}")
            st.write(DISH_INFO.get(best_name, ""))
        else:
            st.warning(f"### Not sure 🤔\nBest guess: **{pretty(best_name)}** ({best_p:.0%}). "
                       "This may not be one of the dishes PlovLens knows, or the photo is unclear.")
        st.write("**Top predictions**")
        for i, p in zip(top.indices.tolist(), top.values.tolist()):
            st.progress(float(p), text=f"{pretty(classes[i])} - {p:.0%}")
