from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from train_model import SAMPLE_RATE, WINDOW_SIZE, ACTIVITIES
from project_utils import normalize_columns, predict_windows

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "human_activity_model.pkl"

st.set_page_config(page_title="Human Activity Monitoring", page_icon="🏃", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


st.title("Human Activity Monitoring")
st.subheader("Early Neurodegenerative Disease Assessment")
st.write("A student prototype that classifies movement patterns from three-axis acceleration CSV data.")
st.warning("Educational prototype only. It does not diagnose Parkinson's disease or any other medical condition.")

with st.sidebar:
    st.header("Project Information")
    st.write("**Algorithm:** Random Forest")
    st.write("**Input:** IMU-style CSV")
    st.write("**Activities:** 6")
    st.write("**Sampling rate:** 50 Hz")
    st.write("**Window size:** 2.56 seconds (128 rows)")
    st.caption("The included model is trained on synthetic demonstration data, not real patient recordings.")

bundle = load_model()
if bundle is None:
    st.error("Trained model not found. Run: python train_model.py")
    st.stop()

st.header("1. Upload movement data")
uploaded = st.file_uploader("Choose a CSV containing X, Y and Z acceleration", type=["csv"])
demo_col1, demo_col2 = st.columns(2)
with demo_col1:
    if st.button("Load mixed activity demo"):
        st.session_state["demo_file"] = "mixed_imu_demo.csv"
with demo_col2:
    if st.button("Load walking demo"):
        st.session_state["demo_file"] = "walking_sample_imu.csv"

source = uploaded
if source is None and st.session_state.get("demo_file"):
    demo_path = BASE_DIR / st.session_state["demo_file"]
    if demo_path.exists():
        source = demo_path

if source is not None:
    try:
        raw = pd.read_csv(source)
        clean = normalize_columns(raw)
        st.success(f"CSV loaded successfully: {len(clean):,} valid rows")
        st.caption(f"Approximate duration: {len(clean) / SAMPLE_RATE:.1f} seconds")
        st.header("2. Sensor data preview")
        st.dataframe(clean.head(10), use_container_width=True)
        chart_data = clean.head(min(len(clean), 500)).copy()
        st.subheader("X-axis acceleration")
        st.line_chart(chart_data.set_index(pd.Index(range(len(chart_data))))[["ax"]], height=170)
        st.subheader("Y-axis acceleration")
        st.line_chart(chart_data.set_index(pd.Index(range(len(chart_data))))[["ay"]], height=170)
        st.subheader("Z-axis acceleration")
        st.line_chart(chart_data.set_index(pd.Index(range(len(chart_data))))[["az"]], height=170)

        results = predict_windows(clean, bundle)
        st.header("3. Activity prediction results")
        st.dataframe(results, use_container_width=True, hide_index=True)
        counts = results["Predicted activity"].value_counts().reindex(ACTIVITIES, fill_value=0)
        left, right = st.columns(2)
        with left:
            st.subheader("Activity distribution")
            st.bar_chart(counts)
        with right:
            st.subheader("Prediction summary")
            st.metric("Windows analysed", len(results))
            st.metric("Most frequent activity", counts.idxmax() if counts.sum() else "N/A")
            st.metric("Average model confidence", f"{results['Confidence (%)'].mean():.1f}%")
        st.download_button("Download prediction results (CSV)", results.to_csv(index=False),
                           file_name="activity_prediction_results.csv", mime="text/csv")
    except Exception as exc:
        st.error(f"Could not process this file: {exc}")
else:
    st.info("Upload a CSV file or select one of the demo buttons above to see activity predictions.")

st.divider()
st.caption("Limitations: synthetic training data is used for demonstration. Results are not validated for clinical or real-world health assessment.")
