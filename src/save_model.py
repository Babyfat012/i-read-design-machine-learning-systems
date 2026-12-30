"""Buổi 5: train mô hình đã chốt rồi lưu ra file để API dùng.

Chạy: uv run python src/save_model.py
"""

import joblib

from compare import build_models
from final_test import MODEL, THRESHOLD
from time_split import load_clean, split_by_time

MODEL_PATH = "model.joblib"

if __name__ == "__main__":
    train, _, _ = split_by_time(load_clean())
    X_train = train.drop(columns="Class")
    model = build_models()[MODEL].fit(X_train, train["Class"])

    # Lưu cả ngưỡng và thứ tự cột, để API dùng đúng những gì đã train
    joblib.dump({"model": model, "threshold": THRESHOLD, "columns": list(X_train.columns)}, MODEL_PATH)
    print(f"Đã lưu {MODEL_PATH}")
