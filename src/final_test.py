"""Buổi 4: chấm mô hình đã chốt trên tập test. Chỉ chạy một lần, không quay lại chỉnh theo kết quả này.

Chạy: uv run python src/final_test.py
"""

from compare import build_models
from threshold import show
from time_split import load_clean, split_by_time

MODEL = "rừng 50 cây"
THRESHOLD = 0.11  # chọn trên validation bằng src/threshold.py

if __name__ == "__main__":
    train, val, test = split_by_time(load_clean())
    model = build_models()[MODEL].fit(train.drop(columns="Class"), train["Class"])

    for name, part in [("validation", val), ("test", test)]:
        prob = model.predict_proba(part.drop(columns="Class"))[:, 1]
        show(name, part["Class"], prob, THRESHOLD)
