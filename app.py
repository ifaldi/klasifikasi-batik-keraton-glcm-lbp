import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

st.set_page_config(
    page_title="Klasifikasi Motif Batik Keraton",
    page_icon="🎨",
    layout="centered",
)

GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]


@st.cache_resource
def load_model(path: str = "model_batik.pkl"):
    return joblib.load(path)


def extract_glcm(gray_img: np.ndarray, distance: int = 1) -> np.ndarray:
    gray_q = (gray_img // 8).astype(np.uint8)
    glcm = graycomatrix(
        gray_q,
        distances=[distance],
        angles=ANGLES,
        levels=32,
        symmetric=True,
        normed=True,
    )
    feats = []
    for prop in GLCM_PROPS:
        feats.extend(graycoprops(glcm, prop).flatten())
    return np.array(feats)


def extract_lbp(gray_img: np.ndarray, P: int = 8, R: int = 1) -> np.ndarray:
    lbp = local_binary_pattern(gray_img, P=P, R=R, method="uniform")
    n_bins = P + 2
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins + 1), range=(0, n_bins))
    return hist.astype("float") / (hist.sum() + 1e-7)


def extract_features(pil_img: Image.Image, img_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    img_rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, img_size)

    glcm_feat = extract_glcm(resized, distance=1)
    lbp_feat = extract_lbp(resized, P=8, R=1)
    fused_feat = np.hstack([glcm_feat, lbp_feat]).reshape(1, -1)
    return fused_feat, resized


st.title("Klasifikasi Motif Batik Keraton")
st.caption("Ekstraksi Fitur Tekstur GLCM + LBP | Kawung, Mega Mendung, Parang, Truntum")

try:
    bundle = load_model("model_batik.pkl")
    model = bundle["model"]
    class_names = bundle["class_names"]
    img_size = tuple(bundle.get("img_size", (64, 64)))
    clf_name = type(model.named_steps["clf"]).__name__
    st.sidebar.success(f"Model aktif: {clf_name}")
    st.sidebar.info(f"Versi scikit-learn model: {bundle.get('sklearn_version', '-')}")
except FileNotFoundError:
    st.error("File `model_batik.pkl` tidak ditemukan. Pastikan file berada di folder yang sama dengan `app.py`.")
    st.stop()

uploaded_file = st.file_uploader(
    "Unggah citra motif batik (.jpg, .jpeg, .png, .webp)",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    features, gray_preview = extract_features(image, img_size)

    pred_idx = model.predict(features)[0]
    pred_label = class_names[pred_idx].replace("_", " ")
    probs = model.predict_proba(features)[0]

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Citra Asli", use_container_width=True)
    with col2:
        st.image(gray_preview, caption=f"Grayscale {img_size[0]}×{img_size[1]}", use_container_width=True)

    st.subheader(f"Hasil Prediksi: **{pred_label}**")
    st.write(f"Tingkat keyakinan: **{probs[pred_idx] * 100:.2f}%**")

    prob_df = pd.DataFrame({
        "Motif": [c.replace("_", " ") for c in class_names],
        "Probabilitas (%)": np.round(probs * 100, 2),
    }).set_index("Motif")
    st.bar_chart(prob_df)