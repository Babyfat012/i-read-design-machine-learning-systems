"""Buổi 4: chọn ngưỡng theo chi phí, rồi mới so sánh các mô hình.

Chạy: uv run python src/threshold.py
"""

import numpy as np
import pandas as pd

from compare import build_models
from time_split import load_clean, split_by_time

COST_MISS = 2_000  # sót một vụ gian lận, nghìn đồng (số giả định)
COST_FALSE_ALARM = 50  # báo nhầm một khách, nghìn đồng (số giả định)
THRESHOLDS = np.arange(1, 100) / 100  # 0.01, 0.02, ..., 0.99


def total_cost(y_true, prob, threshold):
    """Tổng thiệt hại (nghìn đồng) nếu báo mọi giao dịch có prob >= threshold."""
    y_pred = prob >= threshold  # True = báo gian lận

    # Bỏ sót: thực tế gian lận (y_true == 1) nhưng không báo (~y_pred)
    so_vu_sot = ((y_true == 1) & ~y_pred).sum()

    # Báo nhầm: thực tế bình thường (y_true == 0) nhưng lại báo (y_pred)
    so_bao_nham = ((y_true == 0) & y_pred).sum()

    return so_vu_sot * COST_MISS + so_bao_nham * COST_FALSE_ALARM


def best_threshold(y_true, prob):
    """Ngưỡng có tổng thiệt hại thấp nhất trong THRESHOLDS."""
    return min(THRESHOLDS, key=lambda t: total_cost(y_true, prob, t))


def check():
    y = pd.Series([1, 1, 0, 0])
    prob = np.array([0.9, 0.3, 0.4, 0.1])
    assert total_cost(y, prob, 0.5) == 2_000  # sót vụ có prob 0.3
    assert total_cost(y, prob, 0.2) == 50  # bắt đủ hai vụ, báo nhầm một khách
    assert 0.1 < best_threshold(y, prob) <= 0.3
    print("Hai TODO đúng\n")


def show(name, y_true, prob, threshold):
    y_pred = prob >= threshold
    caught = ((y_true == 1) & y_pred).sum()
    false_alarms = ((y_true == 0) & y_pred).sum()
    cost = total_cost(y_true, prob, threshold) / 1000
    print(
        f"{name:20} ngưỡng {threshold:.2f} | bắt {caught}/{(y_true == 1).sum()}, "
        f"báo nhầm {false_alarms:4} | thiệt hại {cost:6.2f} triệu"
    )


if __name__ == "__main__":
    check()
    train, val, _ = split_by_time(load_clean())
    X_train, y_train = train.drop(columns="Class"), train["Class"]
    X_val, y_val = val.drop(columns="Class"), val["Class"]

    models = build_models()
    models.pop("cây không giới hạn", None)  # đã loại vì overfit
    for name, model in models.items():
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_val)[:, 1]  # xác suất gian lận
        show(name, y_val, prob, 0.5)
        show(name, y_val, prob, best_threshold(y_val, prob))
        print()
