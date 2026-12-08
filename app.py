import html
import os
import re

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

# TFLite runtime: light package first, full TensorFlow as a fallback
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # pragma: no cover
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

IMG = 224
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "crop_model.tflite")
LABELS_PATH = os.path.join(HERE, "labels.txt")

st.set_page_config(page_title="Crop Disease Detector", page_icon="🌿", layout="centered")

# ---------------- Theme: light green + gray, white text ----------------
st.markdown(
    """
<style>
.stApp {
    background: linear-gradient(135deg, #6FBF95 0%, #5F6B75 100%);
    background-attachment: fixed;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 760px; padding-top: 2rem; padding-bottom: 3rem; }

/* white text everywhere */
.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
.stApp li, .stApp span, [data-testid="stCaptionContainer"],
[data-testid="stImageCaption"] { color: #FFFFFF !important; }

/* header */
.hero { text-align: center; margin-bottom: 1.2rem; }
.hero h1 { font-size: 2.4rem; font-weight: 800; margin: 0; text-shadow: 0 2px 6px rgba(0,0,0,0.25); }
.hero p { font-size: 1.05rem; opacity: 0.95; margin-top: 0.4rem; }

/* cards */
.card {
    background: rgba(38, 46, 52, 0.55);
    border: 1px solid rgba(255, 255, 255, 0.20);
    border-radius: 16px;
    padding: 1.1rem 1.4rem;
    margin: 0.9rem 0;
}
.card h3 { margin: 0 0 0.6rem 0; font-size: 1.15rem; }

/* result */
.pill {
    display: inline-block; padding: 0.2rem 0.8rem; border-radius: 999px;
    background: rgba(255, 255, 255, 0.22); font-weight: 600; font-size: 0.9rem;
}
.result-name { font-size: 1.5rem; font-weight: 800; margin: 0.5rem 0 0.1rem 0; }
.result-conf { font-size: 1rem; opacity: 0.95; }
.bar-row { margin: 0.7rem 0; }
.bar-label { display: flex; justify-content: space-between; font-size: 0.98rem; margin-bottom: 0.25rem; }
.bar-track { background: rgba(255, 255, 255, 0.22); border-radius: 999px; height: 12px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #C9F5DC, #FFFFFF); }

/* supported crops list */
.crop-list { columns: 2; column-gap: 2rem; margin: 0; padding-left: 1.2rem; }
.crop-list li { margin-bottom: 0.35rem; font-size: 1.02rem; }

/* tabs */
.stTabs [data-baseweb="tab"] p { color: #FFFFFF !important; font-weight: 600; }
.stTabs [data-baseweb="tab-highlight"] { background: #FFFFFF; }
.stTabs [data-baseweb="tab-border"] { background: rgba(255, 255, 255, 0.25); }

/* uploader + camera */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(38, 46, 52, 0.55);
    border: 1px dashed rgba(255, 255, 255, 0.65);
    border-radius: 14px;
}
[data-testid="stFileUploaderDropzone"] * { color: #FFFFFF !important; }
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stCameraInput"] button {
    background: rgba(38, 46, 52, 0.85) !important;
    color: #FFFFFF !important;
    border: 1px solid #FFFFFF !important;
    border-radius: 10px;
}
[data-testid="stFileUploaderFile"] * { color: #FFFFFF !important; }
[data-testid="stCameraInput"] label { color: #FFFFFF !important; }

.footer-note { font-size: 0.85rem; opacity: 0.9; text-align: center; margin-top: 1.5rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------- Model helpers ----------------
@st.cache_resource
def load_model():
    interp = Interpreter(model_path=MODEL_PATH)
    interp.allocate_tensors()
    with open(LABELS_PATH, encoding="utf-8") as f:
        labels = [l.strip() for l in f if l.strip()]
    return interp, labels


def crop_name(label: str) -> str:
    """'Cherry_(including_sour)___Powdery_mildew' -> 'Cherry'"""
    c = label.split("___")[0].replace("_", " ").strip()
    c = re.sub(r"\s*\(including sour\)", "", c)
    if "," in c:  # 'Pepper, bell' -> 'Pepper (bell)'
        a, b = c.split(",", 1)
        c = f"{a.strip()} ({b.strip()})"
    return c


def pretty(label: str) -> str:
    _, _, disease = label.partition("___")
    disease = disease.replace("_", " ").strip()
    return f"{crop_name(label)} - {disease}" if disease else crop_name(label)


def predict(interp, labels, img: Image.Image):
    img = ImageOps.exif_transpose(img).convert("RGB").resize((IMG, IMG))
    x = np.asarray(img, dtype=np.float32)[None]  # raw 0-255, model rescales inside
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    interp.set_tensor(inp["index"], x)
    interp.invoke()
    probs = interp.get_tensor(out["index"])[0]
    top = np.argsort(probs)[::-1][:3]
    return [(labels[i], float(probs[i])) for i in top]


GENERAL_TIP = (
    "Remove and destroy badly infected leaves, avoid watering from above, keep plants "
    "well spaced for airflow, and rotate crops. For the right treatment, ask your local "
    "agriculture office (Krishi Vigyan Kendra) or an agronomist."
)


def advice(label: str, conf: float) -> str:
    if "healthy" in label.lower():
        text = "The leaf looks healthy. Keep monitoring and maintain good watering and spacing."
    else:
        text = GENERAL_TIP
    if conf < 0.6:
        text = ("Low confidence. Retake the photo (one leaf, good daylight, plain background). "
                + text)
    return text


# ---------------- UI ----------------
st.markdown(
    """
<div class="hero">
  <h1>🌿 Crop Disease Detector</h1>
  <p>Take or upload a photo of a <b>single leaf</b> and get an instant diagnosis.</p>
</div>
""",
    unsafe_allow_html=True,
)

if not (os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH)):
    st.error("Model files not found. Add `crop_model.tflite` and `labels.txt` next to `app.py`.")
    st.stop()

interp, labels = load_model()

tab_upload, tab_camera = st.tabs(["📁 Upload", "📷 Camera"])
with tab_upload:
    up = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png", "webp"])
with tab_camera:
    cam = st.camera_input("Take a photo of a leaf")

file = up or cam
if file is not None:
    image = Image.open(file)
    st.image(image, caption="Your photo")
    with st.spinner("Analysing..."):
        results = predict(interp, labels, image)

    best, conf = results[0]
    healthy = "healthy" in best.lower()
    badge = "✅ Healthy" if healthy else "⚠️ Disease detected"

    st.markdown(
        f"""
<div class="card">
  <span class="pill">{badge}</span>
  <div class="result-name">{html.escape(pretty(best))}</div>
  <div class="result-conf">{conf:.0%} confident</div>
</div>
""",
        unsafe_allow_html=True,
    )

    bars = "".join(
        f"""<div class="bar-row">
  <div class="bar-label"><span>{html.escape(pretty(n))}</span><span>{p:.1%}</span></div>
  <div class="bar-track"><div class="bar-fill" style="width:{min(max(p, 0.0), 1.0) * 100:.1f}%"></div></div>
</div>"""
        for n, p in results
    )
    st.markdown(f'<div class="card"><h3>Top 3 predictions</h3>{bars}</div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="card"><h3>Advice</h3><div>{html.escape(advice(best, conf))}</div></div>',
        unsafe_allow_html=True,
    )

# Supported crops: a clean list (crops only, no diseases)
crops = sorted({crop_name(l) for l in labels})
items = "".join(f"<li>{html.escape(c)}</li>" for c in crops)
st.markdown(
    f'<div class="card"><h3>🌱 Supported crops ({len(crops)})</h3><ul class="crop-list">{items}</ul></div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="footer-note">Trained on the PlantVillage dataset (lab-style photos), so accuracy '
    "drops on messy field photos. This is a decision aid, not a substitute for expert advice.</div>",
    unsafe_allow_html=True,
)
