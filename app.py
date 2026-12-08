import os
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


@st.cache_resource
def load_model():
    interp = Interpreter(model_path=MODEL_PATH)
    interp.allocate_tensors()
    with open(LABELS_PATH, encoding="utf-8") as f:
        labels = [l.strip() for l in f if l.strip()]
    return interp, labels


def pretty(name: str) -> str:
    crop, _, disease = name.partition("___")
    crop = crop.replace("_", " ").replace("(including sour)", "").strip(" ,()")
    disease = disease.replace("_", " ").strip()
    return f"{crop} - {disease}" if disease else crop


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
st.title("🌿 Crop Disease Detector")
st.write("Take or upload a photo of a **single leaf** and get an instant diagnosis. "
         "Works offline-trained on 38 crop/disease classes (14 crops).")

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
    st.image(image, caption="Your photo", use_container_width=True)
    with st.spinner("Analysing..."):
        results = predict(interp, labels, image)

    best, conf = results[0]
    if "healthy" in best.lower():
        st.success(f"**{pretty(best)}**  ({conf:.0%} confident)")
    else:
        st.warning(f"**{pretty(best)}**  ({conf:.0%} confident)")

    st.subheader("Top 3 predictions")
    for name, p in results:
        st.write(pretty(name))
        st.progress(min(max(p, 0.0), 1.0), text=f"{p:.1%}")

    st.subheader("Advice")
    st.info(advice(best, conf))

with st.expander("Supported crops and diseases"):
    st.write(", ".join(sorted(pretty(l) for l in labels)))

st.caption(
    "Trained on the PlantVillage dataset (lab-style photos). Accuracy drops on messy field "
    "photos. This is a decision aid, not a substitute for expert advice."
)
