"""Buổi 7: mô hình train thêm dữ liệu mới có đáng thay mô hình cũ không?

Mô hình cũ: train trên 40% giao dịch sớm nhất. Mô hình mới: model.joblib, train trên 60%.
Cả hai chấm trên validation, là các giao dịch xảy ra sau đó.
Chạy: uv run python src/ab_test.py
"""

import joblib
import numpy as np

from compare import build_models
from final_test import MODEL
from threshold import best_threshold, show, total_cost
from time_split import load_clean, split_by_time

N_TESTS = 1000


def split_traffic(n, rng):
    """Tung đồng xu cho n giao dịch: True đi vào mô hình mới, False đi vào mô hình cũ."""
    return rng.random(n) < 0.5


def new_wins(y, prob_old, prob_new, to_new, threshold):
    """Một lần A/B test: mô hình mới có thiệt hại thấp hơn không?"""
    cost_new = total_cost(y[to_new], prob_new[to_new], threshold)
    cost_old = total_cost(y[~to_new], prob_old[~to_new], threshold)
    return cost_new < cost_old


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    assert 450 < split_traffic(1000, rng).sum() < 550
    # Mô hình mới bắt được vụ của nó, mô hình cũ thì sót
    y_demo, bat, sot = np.array([1, 1]), np.array([0.9, 0.9]), np.array([0.1, 0.1])
    to_new_demo = np.array([True, False])
    assert new_wins(y_demo, sot, bat, to_new_demo, 0.5)
    assert not new_wins(y_demo, bat, sot, to_new_demo, 0.5)

    train, val, _ = split_by_time(load_clean())
    artifact = joblib.load("model.joblib")
    columns, threshold = artifact["columns"], artifact["threshold"]

    old_part = train.iloc[: len(train) * 2 // 3]
    old_model = build_models()[MODEL].fit(old_part[columns], old_part["Class"])

    y = val["Class"].to_numpy()
    prob_old = old_model.predict_proba(val[columns])[:, 1]
    prob_new = artifact["model"].predict_proba(val[columns])[:, 1]

    print("Shadow: cả hai mô hình chấm mọi giao dịch")
    show("  cũ", y, prob_old, threshold)
    show("  mới", y, prob_new, threshold)

    # Ngưỡng trên được chọn cho mô hình mới, nên so lại khi mỗi bên dùng ngưỡng tốt nhất của mình
    print("\nShadow, mỗi mô hình một ngưỡng riêng")
    show("  cũ", y, prob_old, best_threshold(y, prob_old))
    show("  mới", y, prob_new, best_threshold(y, prob_new))

    print(f"\nA/B test: mỗi giao dịch chỉ vào một mô hình, làm lại {N_TESTS} lần")
    for name, prob in [("mới đấu với cũ", prob_new), ("cũ đấu với chính nó", prob_old)]:
        wins = np.mean([new_wins(y, prob_old, prob, split_traffic(len(y), rng), threshold) for _ in range(N_TESTS)])
        print(f"  {name:20} bên thử nghiệm thắng {wins:.0%} số lần")
