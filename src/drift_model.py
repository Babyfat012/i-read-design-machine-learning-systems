"""Buổi 6: số tiền tăng gấp 3 thì mô hình có hỏng không?

Cần model.joblib (chạy src/save_model.py trước).
Chạy: uv run python src/drift_model.py
"""

import joblib

from drift import simulate_tet
from time_split import load_clean, split_by_time

if __name__ == "__main__":
    artifact = joblib.load("model.joblib")
    _, val, _ = split_by_time(load_clean())

    for name, df in [("bình thường", val), ("tiền gấp 3", simulate_tet(val))]:
        flagged = artifact["model"].predict_proba(df[artifact["columns"]])[:, 1] >= artifact["threshold"]
        fraud = df["Class"] == 1
        print(f"{name:12} bắt {(flagged & fraud).sum()}/{fraud.sum()}, báo nhầm {(flagged & ~fraud).sum()}")
