from pathlib import Path
import numpy as np
import pandas as pd
from train_model import ACTIVITIES, SAMPLE_RATE, WINDOW_SIZE, make_window

BASE = Path(__file__).resolve().parent
rng = np.random.default_rng(7)

walking = make_window("Walking", rng)
pd.DataFrame(walking, columns=["ax", "ay", "az"]).to_csv(BASE / "walking_sample_imu.csv", index=False)

parts = []
for activity in ACTIVITIES:
    for _ in range(3):
        parts.append(pd.DataFrame(make_window(activity, rng), columns=["ax", "ay", "az"]))
pd.concat(parts, ignore_index=True).to_csv(BASE / "mixed_imu_demo.csv", index=False)
print("Created walking_sample_imu.csv and mixed_imu_demo.csv")
