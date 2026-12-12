import json

import joblib
import streamlit as st

import train
from src.model import FEATURES, MEASURES, METRICS_PATH, MODEL_PATH, predict_malignant

st.set_page_config(page_title="Tumour Check", page_icon="🔬", layout="centered")

st.markdown("""
<style>
.card{border-radius:14px;padding:1.4rem 1.8rem;margin:1.2rem 0 .6rem 0;border-left:10px solid}
.card .big{font-size:2.2rem;font-weight:700;line-height:1.15}
.benign{background:#eaf7ee;border-color:#2e9e57}
.uncertain{background:#fff6e0;border-color:#e0a100}
.malignant{background:#fdeaea;border-color:#d63b3b}
.note{color:#667;font-size:.88rem}
</style>
""", unsafe_allow_html=True)

LABELS = {
    "radius": "Radius", "texture": "Texture", "perimeter": "Perimeter", "area": "Area",
    "smoothness": "Smoothness", "compactness": "Compactness", "concavity": "Concavity",
    "concave points": "Concave points", "symmetry": "Symmetry",
    "fractal_dimension": "Fractal dimension"}
HELP = {
    "radius": "Average distance from the centre of the cell nucleus to its edge.",
    "texture": "Variation in grey-scale values across the nucleus.",
    "perimeter": "Length of the outline of the nucleus.",
    "area": "Area covered by the nucleus.",
    "smoothness": "How smooth the outline is (local variation in radius).",
    "compactness": "Perimeter squared divided by area, minus 1.",
    "concavity": "How deep the dents in the outline are.",
    "concave points": "Number of dents in the outline.",
    "symmetry": "How symmetric the nucleus is.",
    "fractal_dimension": "How irregular the outline is (coastline approximation)."}


@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        with st.spinner("Getting things ready for the first time..."):
            train.main()
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_stats():
    return json.loads(METRICS_PATH.read_text())["feature_stats"]


model, stats = get_model(), get_stats()


def fill(kind):
    for f in FEATURES:
        st.session_state[f] = round(stats[f][f"{kind}_median"], 5)


if FEATURES[0] not in st.session_state:
    fill("benign")

st.title("🔬 Tumour Check")
st.write("Enter the cell-nucleus measurements from a breast-tissue sample (fine needle "
         "aspirate). The tool estimates whether the tumour is more likely benign or malignant.")

b1, b2, _ = st.columns([1.3, 1.3, 1])
b1.button("Try a typical benign sample", on_click=fill, args=("benign",))
b2.button("Try a typical malignant sample", on_click=fill, args=("malignant",))

with st.form("form"):
    h = st.columns([2, 1, 1, 1])
    for col, title in zip(h, ["Measurement", "Average", "Variation", "Largest"]):
        col.markdown(f"**{title}**")
    for m in MEASURES:
        row = st.columns([2, 1, 1, 1])
        row[0].markdown(f"**{LABELS[m]}**", help=HELP[m])
        for col, suffix in zip(row[1:], ("mean", "se", "worst")):
            f = f"{m}_{suffix}"
            col.number_input(f, min_value=0.0, max_value=float(stats[f]["max"]) * 2,
                             step=float(stats[f]["max"]) / 500, format="%.4f", key=f,
                             label_visibility="collapsed")
    go = st.form_submit_button("Check sample", type="primary")

if go:
    values = {f: st.session_state[f] for f in FEATURES}
    odd = [LABELS[m] for m in MEASURES if values[f"{m}_worst"] < values[f"{m}_mean"]]
    if odd:
        st.warning("The largest value is normally at least the average. Please check: "
                   + ", ".join(odd) + ".")
    p = predict_malignant(model, values)
    if p < 0.2:
        cls, title, msg = "benign", "Likely benign", "The measurements look like those of benign tumours."
    elif p < 0.5:
        cls, title, msg = "uncertain", "Uncertain", "The result is not clear. Further tests are needed."
    else:
        cls, title, msg = "malignant", "Likely malignant", "The measurements look like those of malignant tumours."
    st.markdown(f'<div class="card {cls}"><div class="big">{title}</div>{msg}'
                f'<br><b>Estimated chance of malignancy: {p * 100:.0f}%</b></div>',
                unsafe_allow_html=True)
    st.progress(min(max(p, 0.0), 1.0))
    st.markdown('<p class="note">Educational tool only, not a medical device and not a diagnosis. '
                'Any breast abnormality must be assessed by a doctor.</p>',
                unsafe_allow_html=True)
