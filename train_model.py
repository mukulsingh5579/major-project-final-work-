from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

BASE = Path(__file__).resolve().parent
SAMPLE_RATE = 50
WINDOW_SECONDS = 2.56
WINDOW_SIZE = int(SAMPLE_RATE * WINDOW_SECONDS)
ACTIVITIES = ["Walking", "Sitting", "Standing", "Turning", "Lying", "Stairs"]
AXES = ["ax", "ay", "az"]

def extract_features(window):
    """Return 11 simple features from a (128, 3) acceleration window."""
    x = np.asarray(window, dtype=float)
    if x.shape != (WINDOW_SIZE, 3):
        raise ValueError(f"Expected window shape ({WINDOW_SIZE}, 3), got {x.shape}")
    feats = []
    for col in range(3):
        signal = x[:, col]
        feats.extend([
            float(np.mean(signal)),
            float(np.std(signal)),
            float(np.percentile(signal, 25)),
            float(np.percentile(signal, 75)),
        ])
    magnitude = np.sqrt(np.sum(x ** 2, axis=1))
    centered = magnitude - np.mean(magnitude)
    spectrum = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(len(centered), d=1 / SAMPLE_RATE)
    dominant_frequency = float(freqs[1 + np.argmax(spectrum[1:])]) if len(spectrum) > 1 else 0.0
    peak_rate = float(np.mean(np.abs(np.diff(centered)) > np.std(centered)))
    # Keep the model compact: 4 summary features from X plus 4 from Y/Z
    # are reduced to 8 axis stats, plus frequency, peak rate and magnitude mean.
    axis_stats = feats[:8]
    return np.asarray(axis_stats + [
        dominant_frequency,
        peak_rate,
        float(np.mean(magnitude))
    ], dtype=float)

def make_window(activity, rng):
    t = np.arange(WINDOW_SIZE) / SAMPLE_RATE
    noise = lambda scale: rng.normal(0, scale, WINDOW_SIZE)
    if activity == "Walking":
        x = 0.25*np.sin(2*np.pi*1.8*t) + noise(.08)
        y = 0.18*np.sin(2*np.pi*1.8*t + .6) + noise(.07)
        z = 1.0 + 0.30*np.abs(np.sin(2*np.pi*1.8*t)) + noise(.08)
    elif activity == "Sitting":
        x, y, z = noise(.025), noise(.025), 1.0 + noise(.025)
    elif activity == "Standing":
        x, y, z = noise(.04), noise(.04), 1.0 + noise(.04)
    elif activity == "Turning":
        x = .22*np.sin(2*np.pi*.45*t) + noise(.06)
        y = .25*np.cos(2*np.pi*.45*t) + noise(.06)
        z = 1.0 + .06*np.sin(2*np.pi*.45*t) + noise(.05)
    elif activity == "Lying":
        x, y, z = .05 + noise(.025), .03 + noise(.025), .15 + noise(.025)
    else:  # Stairs
        x = .30*np.sin(2*np.pi*1.25*t) + noise(.10)
        y = .22*np.sin(2*np.pi*1.25*t + .8) + noise(.09)
        z = 1.0 + .42*np.abs(np.sin(2*np.pi*1.25*t)) + noise(.10)
    return np.column_stack([x, y, z])

def build_dataset(samples_per_class=240, seed=42):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for activity in ACTIVITIES:
        for _ in range(samples_per_class):
            window = make_window(activity, rng)
            X.append(extract_features(window))
            y.append(activity)
    return np.asarray(X), np.asarray(y)

def main():
    X, y = build_dataset()
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, encoded, test_size=.25, random_state=42, stratify=encoded
    )
    model = RandomForestClassifier(n_estimators=180, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    bundle = {"model": model, "label_encoder": encoder, "sample_rate": SAMPLE_RATE,
              "window_size": WINDOW_SIZE, "activities": ACTIVITIES}
    joblib.dump(bundle, BASE / "human_activity_model.pkl")
    pd.DataFrame(classification_report(y_test, pred, target_names=encoder.classes_,
                                       output_dict=True)).transpose().to_csv(BASE / "model_metrics.csv")
    pd.DataFrame(confusion_matrix(y_test, pred),
                 index=encoder.classes_, columns=encoder.classes_).to_csv(BASE / "confusion_matrix.csv")
    (BASE / "training_summary.txt").write_text(
        f"Holdout accuracy on synthetic generated data: {accuracy:.4f}\n"
        "This is a software demonstration result, not real-world or clinical validation.\n",
        encoding="utf-8"
    )
    print(f"Training complete. Synthetic holdout accuracy: {accuracy:.3%}")
    print(f"Saved model: {BASE / 'human_activity_model.pkl'}")

if __name__ == "__main__":
    main()
