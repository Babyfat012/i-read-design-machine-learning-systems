"""Buổi 5: đo thời gian API trả lời một giao dịch, so 6 nhân CPU với 1 nhân.

Đo ngay trong Python nên chưa tính thời gian đi qua mạng.
Chạy: uv run python src/latency.py
"""

import time

import numpy as np
from fastapi.testclient import TestClient

from api import app, model
from time_split import load_clean, split_by_time

N_REQUESTS = 500


def p50_p99(times):
    """Trả về (p50, p99) của danh sách thời gian."""
    p50 = float(np.percentile(times, 50))
    p99 = float(np.percentile(times, 99))
    return p50, p99


def measure(client, bodies):
    """Gửi từng giao dịch một, trả về thời gian của mỗi lần (mili giây)."""
    times = []
    for body in bodies:
        start = time.perf_counter()
        client.post("/predict", json=body).raise_for_status()
        times.append((time.perf_counter() - start) * 1000)
    return times


if __name__ == "__main__":
    assert np.allclose(p50_p99(range(1, 101)), (50.5, 99.01))

    _, val, _ = split_by_time(load_clean())
    v_columns = [f"V{i}" for i in range(1, 29)]
    bodies = [
        {"Time": row["Time"], "Amount": row["Amount"], "V": [row[c] for c in v_columns]}
        for row in val.head(N_REQUESTS).to_dict("records")
    ]

    client = TestClient(app)
    measure(client, bodies[:20])  # chạy nháp cho nóng máy, không tính
    for n_jobs in (6, 1):
        model.n_jobs = n_jobs
        times = measure(client, bodies)
        p50, p99 = p50_p99(times)
        print(f"{n_jobs} nhân: trung bình {np.mean(times):5.1f} ms | p50 {p50:5.1f} ms | p99 {p99:5.1f} ms")
