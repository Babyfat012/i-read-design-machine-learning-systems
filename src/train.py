"""Buổi 2: so sánh ba mô hình trên tập validation.

Chạy: uv run python src/train.py
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression  # dùng ở TODO 1, 2
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline import recall_precision, split


def with_scaler(model):
    """Đưa các cột về cùng thang đo trước khi vào mô hình (Amount tới 25.691, V1-V28 thì nhỏ)."""
    return make_pipeline(StandardScaler(), model)


def train_plain(X, y):
    """Logistic regression, mọi giao dịch bị phạt ngang nhau."""
    # Bước 1: tạo mô hình LogisticRegression
    model = LogisticRegression(max_iter=1000)

    # Bước 2: bọc bằng hàm with_scaler (để tự chuẩn hóa dữ liệu trước khi train)
    pipe = with_scaler(model)

    # Bước 3: huấn luyện mô hình trên dữ liệu X, y
    pipe.fit(X, y)

    # Bước 4: trả về mô hình đã huấn luyện
    return pipe


def train_weighted(X, y):
    """Logistic regression, phạt nặng hơn khi sai ở vụ gian lận."""
    # Bước 1: tạo mô hình có thêm class_weight="balanced"
    model = LogisticRegression(max_iter=1000, class_weight="balanced")

    # Bước 2: bọc bằng with_scaler
    pipe = with_scaler(model)

    # Bước 3: huấn luyện mô hình
    pipe.fit(X, y)

    # Bước 4: trả về mô hình đã huấn luyện
    return pipe


def f1_score(recall, precision):
    """Điểm chung của recall và precision: một trong hai thấp thì F1 cũng thấp."""
    total = recall + precision
    return 2 * recall * precision / total if total else 0.0


def report(name, y_true, y_pred):
    recall, precision = recall_precision(y_true, y_pred)
    caught = ((y_true == 1) & (y_pred == 1)).sum()
    false_alarms = ((y_true == 0) & (y_pred == 1)).sum()
    print(
        f"{name:22} recall={recall:.3f} precision={precision:.3f} "
        f"F1={f1_score(recall, precision):.3f} | "
        f"bắt {caught}/{(y_true == 1).sum()}, báo nhầm {false_alarms}"
    )


if __name__ == "__main__":
    train, val, _ = split(pd.read_csv("data/creditcard.csv"))  # chưa đụng tới test
    X_train, y_train = train.drop(columns="Class"), train["Class"]
    X_val, y_val = val.drop(columns="Class"), val["Class"]

    plain = train_plain(X_train, y_train)
    weighted = train_weighted(X_train, y_train)

    report("luôn đoán bình thường", y_val, y_val * 0)
    report("logistic regression", y_val, plain.predict(X_val))
    report("có class weight", y_val, weighted.predict(X_val))
