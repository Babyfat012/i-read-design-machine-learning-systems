"""Buổi 9: chia giao dịch thành nhóm bằng k-means, KHÔNG cho mô hình xem đáp án (Class).

Chia nhóm xong mới mở đáp án, xem gian lận có dồn vào nhóm nào không.
Chạy: uv run python src/cluster.py
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from time_split import load_clean, split_by_time

K = 6


def scale(X):
    """Đưa mọi cột về cùng thang đo."""
    return StandardScaler().fit_transform(X)


def make_clusters(X, k):
    """Trả về số thứ tự nhóm của từng giao dịch."""
    return KMeans(n_clusters=k, n_init=3, random_state=42).fit_predict(X)


def show_clusters(name, labels, is_fraud):
    print(f"\n{name}")
    for cluster in range(labels.max() + 1):
        in_cluster = labels == cluster
        frauds = is_fraud[in_cluster].sum()
        print(f"  nhóm {cluster}: {in_cluster.sum():7} giao dịch, {frauds:3} gian lận ({frauds / in_cluster.sum():6.2%})")


if __name__ == "__main__":
    assert np.allclose(scale(np.array([[1.0], [3.0]])), [[-1], [1]])
    demo = make_clusters(np.array([[0.0], [1.0], [100.0], [101.0]]), 2)
    assert demo[0] == demo[1] != demo[2] == demo[3]

    train, _, _ = split_by_time(load_clean())
    X = train.drop(columns=["Time", "Class"])  # bỏ Class: mô hình không được thấy đáp án
    is_fraud = train["Class"].to_numpy()
    print(f"Tỷ lệ gian lận chung: {is_fraud.mean():.2%}")

    show_clusters("Chưa scale", make_clusters(X, K), is_fraud)
    show_clusters("Đã scale", make_clusters(scale(X), K), is_fraud)
