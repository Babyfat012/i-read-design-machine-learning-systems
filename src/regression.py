"""Buổi 9: dự đoán số tiền (Amount) từ V1 đến V28 bằng linear regression.

Chạy: uv run python src/regression.py
"""

import numpy as np
from sklearn.linear_model import LinearRegression

from time_split import load_clean, split_by_time


def mae(y_true, y_pred):
    """Trung bình mỗi lần đoán lệch bao nhiêu tiền, không kể lệch lên hay xuống."""
    return np.abs(y_true - y_pred).mean()


def train_and_predict(X_train, y_train, X_val):
    """Train LinearRegression rồi đoán số tiền cho X_val."""
    return LinearRegression().fit(X_train, y_train).predict(X_val)


def rmse(y_true, y_pred):
    """Giống MAE nhưng phạt rất nặng những lần đoán lệch nhiều."""
    return np.sqrt(((y_true - y_pred) ** 2).mean())


def show(name, y_true, y_pred):
    print(f"{name:20} MAE {mae(y_true, y_pred):6.1f} | RMSE {rmse(y_true, y_pred):6.1f}")


if __name__ == "__main__":
    assert mae(np.array([10, 20]), np.array([12, 16])) == 3  # lệch 2 và 4

    train, val, _ = split_by_time(load_clean())
    columns = [f"V{i}" for i in range(1, 29)]
    y_val = val["Amount"]

    show("luôn đoán trung bình", y_val, np.full(len(val), train["Amount"].mean()))
    pred = train_and_predict(train[columns], train["Amount"], val[columns])
    show("linear regression", y_val, pred)
    show("  ép số âm về 0", y_val, pred.clip(0))
    print(f"Số lần đoán ra số tiền âm: {(pred < 0).sum()} trên {len(val)}")
