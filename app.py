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

st.markdown("""
<style>
.stApp { background: #000; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 760px; padding-top: 2rem; }
.stApp, .stApp h1, .stApp h3, .stApp p, .stApp label, .stApp li, .stApp span { color: #E8FBEF !important; }
.stApp h1 { color: #3DDC84 !important; text-align: center; }
.card { background: #07150D; border: 1px solid #1F6B42; border-radius: 12px; padding: 1rem 1.3rem; margin: .8rem 0; }
.card h3 { color: #3DDC84 !important; font-size: 1.15rem; margin: 0 0 .5rem; }
.name { font-size: 1.5rem; font-weight: 800; }
.track { background: #143823; border-radius: 99px; height: 10px; margin: .2rem 0 .7rem; }
.fill { background: #3DDC84; border-radius: 99px; height: 10px; }
.row { display: flex; justify-content: space-between; gap: 1rem; }
[data-testid="stFileUploaderDropzone"] { background: #07150D; border: 1px dashed #3DDC84; }
[data-testid="stFileUploaderDropzone"] button, [data-testid="stCameraInput"] button {
    background: #0F3D24 !important; border: 1px solid #3DDC84 !important; }
.stTabs [data-baseweb="tab-highlight"] { background: #3DDC84; }
</style>
""", unsafe_allow_html=True)

# Keyword in the disease name -> precautions. Order matters: specific names come first.
PRECAUTIONS = [
    ("apple scab", ["Rake and destroy fallen leaves.", "Prune for airflow.", "Plant scab-resistant varieties."]),
    ("black rot", ["Remove mummified fruit and dead wood.", "Prune infected parts.", "Keep the canopy open and dry."]),
    ("cedar", ["Remove nearby juniper/cedar galls where possible.", "Choose resistant apple varieties.", "Watch leaves closely in spring."]),
    ("powdery mildew", ["Space plants for airflow.", "Avoid excess nitrogen.", "Remove badly affected leaves."]),
    ("cercospora", ["Rotate away from maize.", "Clear or bury crop residue.", "Use tolerant hybrids."]),
    ("northern leaf blight", ["Use resistant hybrids.", "Rotate crops.", "Manage leftover residue."]),
    ("esca", ["Prune in dry weather with clean tools.", "Remove dead wood and badly affected vines.", "Protect large pruning cuts."]),
    ("isariopsis", ["Remove infected and fallen leaves.", "Open the canopy.", "Avoid wetting the foliage."]),
    ("citrus greening", ["There is no cure; report it to your agriculture office.", "Control the citrus psyllid insect.", "Use certified disease-free saplings."]),
    ("bacterial spot", ["Use clean seed and seedlings.", "Do not work among wet plants.", "Rotate crops and avoid overhead watering."]),
    ("early blight", ["Remove lower infected leaves.", "Mulch to stop soil splash.", "Rotate crops and keep plants well fed."]),
    ("late blight", ["Act quickly: it spreads fast in cool, wet weather.", "Destroy infected plants.", "Use healthy seed and avoid overhead watering."]),
    ("leaf scorch", ["Remove infected leaves.", "Water at the base.", "Renew old, crowded beds."]),
    ("leaf mold", ["Lower humidity and ventilate.", "Water at the base.", "Remove infected leaves."]),
    ("septoria", ["Remove infected leaves or residue.", "Rotate crops.", "Use resistant varieties."]),
    ("spider mites", ["Check leaf undersides.", "Wash mites off with water.", "Avoid dust and drought stress."]),
    ("target spot", ["Improve airflow.", "Remove infected leaves and residue.", "Avoid long periods of leaf wetness."]),
    ("yellow leaf curl", ["Control whiteflies with nets or sticky traps.", "Pull out infected plants.", "Use resistant varieties."]),
    ("mosaic", ["Remove infected plants.", "Wash hands and disinfect tools.", "Do not handle tobacco before touching plants."]),
    ("stripe rust", ["Scout often in cool, moist weather.", "Grow resistant varieties.", "Report spreading patches early."]),
    ("brown rust", ["Grow resistant varieties.", "Remove volunteer wheat.", "Avoid late sowing and excess nitrogen."]),
    ("rust", ["Grow resistant varieties.", "Scout regularly.", "Remove badly infected leaves."]),
    ("bacterial blight", ["Drain the field between irrigations.", "Avoid excess nitrogen.", "Use clean seed and resistant varieties."]),
    ("brown spot", ["Correct soil nutrient shortages.", "Use clean, treated seed.", "Avoid water stress."]),
    ("blast", ["Avoid excess nitrogen.", "Keep water steady in the field.", "Use resistant varieties."]),
    ("tungro", ["Control green leafhoppers.", "Remove infected plants and stubble.", "Sow together with neighbouring fields."]),
    ("manganese", ["Test the soil.", "Improve drainage and avoid overwatering.", "Repot in fresh mix and pause micronutrient feeds."]),
    ("bacterial wilt", ["Isolate the plant.", "Discard rotting parts and old soil.", "Disinfect tools and pots."]),
]
EXPERT = "For chemical treatment and doses, ask your local Krishi Vigyan Kendra or an agronomist."


@st.cache_resource
def load_model():
    interp = Interpreter(model_path=MODEL_PATH)
    interp.allocate_tensors()
    with open(LABELS_PATH, encoding="utf-8") as f:
        labels = [l.strip() for l in f if l.strip()]
    return interp, labels


def crop_name(label):
    c = label.split("___")[0].replace("_", " ")
    c = re.sub(r"\s*\(including sour\)", "", c).strip()
    if "," in c:
        a, b = c.split(",", 1)
        c = f"{a.strip()} ({b.strip()})"
    return c


def disease_name(label):
    return label.partition("___")[2].replace("_", " ").strip()


def precautions(label):
    d = disease_name(label).lower()
    if "healthy" in d:
        return ["The leaf looks healthy.", "Keep monitoring.", "Maintain good watering and spacing."]
    for key, tips in PRECAUTIONS:
        if key in d:
            return tips + [EXPERT]
    return ["Remove badly infected leaves.", "Keep plants well spaced.", EXPERT]


def predict(interp, labels, img):
    img = ImageOps.exif_transpose(img).convert("RGB").resize((IMG, IMG))
    x = np.asarray(img, dtype=np.float32)[None]  # raw 0-255, model rescales inside
    interp.set_tensor(interp.get_input_details()[0]["index"], x)
    interp.invoke()
    probs = interp.get_tensor(interp.get_output_details()[0]["index"])[0]
    return [(labels[i], float(probs[i])) for i in np.argsort(probs)[::-1][:3]]


def card(title, body):
    st.markdown(f'<div class="card"><h3>{title}</h3>{body}</div>', unsafe_allow_html=True)


st.title("🌿 Crop Disease Detector")
st.write("Take or upload a photo of a **single leaf** to get a diagnosis and precautions.")

if not (os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH)):
    st.error("Add `crop_model.tflite` and `labels.txt` next to `app.py`.")
    st.stop()

interp, labels = load_model()
if interp.get_output_details()[0]["shape"][-1] != len(labels):
    st.error("The model and labels.txt don't match. Upload both from the same training run.")
    st.stop()

tab_upload, tab_camera = st.tabs(["📁 Upload", "📷 Camera"])
with tab_upload:
    up = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png", "webp"])
with tab_camera:
    cam = st.camera_input("Take a photo of a leaf")

file = up or cam
if file is not None:
    try:
        image = Image.open(file)
        image.load()
    except Exception:
        st.error("That image could not be read. Try another photo.")
        st.stop()
    st.image(image, caption="Your photo")
    with st.spinner("Analysing..."):
        results = predict(interp, labels, image)

    best, conf = results[0]
    status = "✅ Healthy" if "healthy" in best.lower() else "⚠️ Disease detected"
    card(status, f'<div class="name">{html.escape(crop_name(best))}: {html.escape(disease_name(best))}</div>'
                 f"<div>{conf:.0%} confident</div>")
    if conf < 0.6:
        st.warning("Low confidence. Retake the photo: one leaf, daylight, plain background.")

    card("Precautions", "<ul>" + "".join(f"<li>{html.escape(t)}</li>" for t in precautions(best)) + "</ul>")

    card("Top 3 predictions", "".join(
        f'<div class="row"><span>{html.escape(crop_name(n))}: {html.escape(disease_name(n))}</span>'
        f'<span>{p:.1%}</span></div><div class="track"><div class="fill" style="width:{p * 100:.1f}%"></div></div>'
        for n, p in results))

crops = sorted({crop_name(l) for l in labels})
card(f"🌱 Supported crops ({len(crops)})",
     '<ul style="columns:2">' + "".join(f"<li>{html.escape(c)}</li>" for c in crops) + "</ul>")

st.caption("Trained on PlantVillage plus additional crop images. Accuracy drops on messy field "
           "photos. This is a decision aid, not a substitute for expert advice.")
