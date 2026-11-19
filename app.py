import json
import os

import cv2
import numpy as np
import streamlit as st
from skimage.transform import resize
from tensorflow.keras.models import load_model

MODEL_PATH = "leaf_classifier.keras"
CLASSES_PATH = "class_names.json"
IMG_SIZE = 224

st.set_page_config(page_title="Coffee Leaf Classifier", page_icon="🍃", layout="centered")

# ------------------------------------------------------------------ styling
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 860px;}
    .hero {
        background: linear-gradient(135deg, #14532d 0%, #16a34a 100%);
        padding: 2rem 2rem 1.6rem 2rem; border-radius: 18px; color: #fff;
        margin-bottom: 1.5rem; box-shadow: 0 6px 20px rgba(22,101,52,.25);
    }
    .hero h1 {margin: 0; font-size: 2.1rem; color: #fff;}
    .hero p {margin: .4rem 0 0 0; opacity: .92; font-size: 1.02rem;}
    .result-card {
        border: 1px solid rgba(22,163,74,.35); border-left: 6px solid #16a34a;
        background: rgba(22,163,74,.08); padding: 1.1rem 1.3rem;
        border-radius: 14px; margin: 1rem 0;
    }
    .result-card .tag {font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; opacity: .7;}
    .result-card .label {font-size: 1.7rem; font-weight: 700; margin: .1rem 0;}
    .result-card .conf {font-size: 1rem; opacity: .85;}
    .bar-row {margin: .55rem 0;}
    .bar-head {display: flex; justify-content: space-between; font-size: .92rem; margin-bottom: 3px;}
    .bar-bg {background: rgba(128,128,128,.2); border-radius: 8px; height: 10px; overflow: hidden;}
    .bar-fill {height: 10px; border-radius: 8px; background: linear-gradient(90deg,#22c55e,#16a34a);}
    .bar-fill.top {background: linear-gradient(90deg,#16a34a,#14532d);}
    .stTabs [data-baseweb="tab"] {font-size: 1rem; padding: .6rem 1.1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>🍃 Coffee Leaf Classifier</h1>
        <p>Upload a leaf image, snap a photo, or go live with your webcam to get an instant prediction.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ model
@st.cache_resource(show_spinner="Loading model...")
def load_assets():
    model = load_model(MODEL_PATH)
    with open(CLASSES_PATH) as f:
        classes = json.load(f)
    return model, classes


try:
    model, classes = load_assets()
except Exception as e:
    st.error(f"Could not load the model or class names: {e}")
    st.info(f"Make sure `{MODEL_PATH}` and `{CLASSES_PATH}` are in the same folder as app.py.")
    st.stop()


def pretty(name):
    return str(name).replace("_", " ").strip().title()


def preprocess(rgb):
    """Same as training: skimage resize to 224x224 -> floats in 0-1."""
    img = resize(rgb, (IMG_SIZE, IMG_SIZE))
    return np.expand_dims(img.astype("float32"), axis=0)


def predict(rgb):
    probs = model(preprocess(rgb), training=False).numpy()[0]
    idx = int(np.argmax(probs))
    return idx, probs


def decode_bytes(data):
    """Bytes -> RGB array (OpenCV reads BGR, the model needs RGB)."""
    arr = np.frombuffer(data, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def show_result(rgb):
    idx, probs = predict(rgb)
    st.markdown(
        f"""
        <div class="result-card">
            <div class="tag">Prediction</div>
            <div class="label">{pretty(classes[idx])}</div>
            <div class="conf">Confidence: <b>{probs[idx] * 100:.1f}%</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**Class probabilities**")
    order = np.argsort(probs)[::-1]
    for rank, i in enumerate(order):
        pct = probs[i] * 100
        cls = "bar-fill top" if rank == 0 else "bar-fill"
        st.markdown(
            f"""
            <div class="bar-row">
                <div class="bar-head"><span>{pretty(classes[i])}</span><span>{pct:.1f}%</span></div>
                <div class="bar-bg"><div class="{cls}" style="width:{pct:.1f}%"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("About")
    st.write("A MobileNetV2 transfer-learning model trained on the RoCoLe Robusta coffee leaf dataset.")
    st.write("**Classes**")
    for c in classes:
        st.markdown(f"- {pretty(c)}")
    st.divider()
    cam_index = st.number_input("Camera index (live tab)", min_value=0, max_value=5, value=0, step=1,
                                help="Try 1 if the wrong camera opens.")
    st.caption("Tip: use a clear, close-up photo of a single leaf for best results.")

# ------------------------------------------------------------------ tabs
mode = st.radio(
    "Mode",
    ["📁 Upload", "📸 Take photo", "🎥 Live webcam"],
    horizontal=True,
    label_visibility="collapsed",
)
# Only the selected mode is rendered, so the browser camera (Take photo)
# is released before OpenCV opens it (Live webcam).

if mode == "📁 Upload":
    file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])
    if file:
        rgb = decode_bytes(file.getvalue())
        if rgb is None:
            st.error("Could not read that image. Try another file.")
        else:
            st.image(rgb, caption="Uploaded image", use_container_width=True)
            show_result(rgb)

if mode == "📸 Take photo":
    shot = st.camera_input("Take a picture of a leaf")
    if shot:
        rgb = decode_bytes(shot.getvalue())
        if rgb is not None:
            show_result(rgb)

if mode == "🎥 Live webcam":
    st.caption("Runs on the computer hosting this app, so it works when you launch Streamlit locally.")
    run = st.toggle("Start live camera", value=False)
    frame_slot = st.empty()
    info_slot = st.empty()

    if run:
        if os.name == "nt":  # Windows: DirectShow opens the camera more reliably
            cap = cv2.VideoCapture(int(cam_index), cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(int(cam_index))
        if not cap.isOpened():
            st.error("Could not open the camera. Check permissions or change the camera index in the sidebar.")
        else:
            n = 0
            label_text = "Analyzing..."
            probs = None
            try:
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        st.warning("Camera stopped sending frames.")
                        break
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                    n += 1
                    if n % 3 == 0:  # predict every 3rd frame for smoother video
                        idx, probs = predict(rgb)
                        label_text = f"{pretty(classes[idx])}  {probs[idx] * 100:.0f}%"

                    out = rgb.copy()
                    cv2.rectangle(out, (0, 0), (out.shape[1], 46), (20, 83, 45), -1)
                    cv2.putText(out, label_text, (14, 32), cv2.FONT_HERSHEY_SIMPLEX,
                                0.95, (255, 255, 255), 2, cv2.LINE_AA)
                    frame_slot.image(out, channels="RGB", use_container_width=True)
            finally:
                cap.release()
    else:
        info_slot.info("Turn on the toggle above to start the camera. Turn it off to stop.")