import numpy as np
import pandas as pd
from train_model import extract_features, SAMPLE_RATE, WINDOW_SIZE

def normalize_columns(frame):
    lookup = {str(c).strip().lower().replace(" ", "_"): c for c in frame.columns}
    aliases = {
        "ax": ["ax", "x", "acc_x", "acceleration_x", "x_acceleration"],
        "ay": ["ay", "y", "acc_y", "acceleration_y", "y_acceleration"],
        "az": ["az", "z", "acc_z", "acceleration_z", "z_acceleration"],
    }
    chosen = {}
    for target, names in aliases.items():
        match = next((lookup[n] for n in names if n in lookup), None)
        if match is None:
            raise ValueError("CSV must contain X, Y and Z acceleration columns (for example ax, ay, az or x, y, z).")
        chosen[target] = match
    clean = frame[[chosen["ax"], chosen["ay"], chosen["az"]]].copy()
    clean.columns = ["ax", "ay", "az"]
    for col in clean.columns:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    clean = clean.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    if len(clean) < WINDOW_SIZE:
        raise ValueError(f"At least {WINDOW_SIZE} valid rows are required for one window.")
    return clean

def predict_windows(frame, bundle):
    values = frame[["ax", "ay", "az"]].to_numpy(dtype=float)
    model, encoder = bundle["model"], bundle["label_encoder"]
    rows = []
    for start in range(0, len(values) - WINDOW_SIZE + 1, WINDOW_SIZE):
        window = values[start:start + WINDOW_SIZE]
        features = extract_features(window).reshape(1, -1)
        encoded = int(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]
        rows.append({
            "Window": len(rows) + 1,
            "Start time (s)": round(start / SAMPLE_RATE, 2),
            "End time (s)": round((start + WINDOW_SIZE) / SAMPLE_RATE, 2),
            "Predicted activity": encoder.inverse_transform([encoded])[0],
            "Confidence (%)": round(float(probabilities.max()) * 100, 1),
        })
    return pd.DataFrame(rows)
