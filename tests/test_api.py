"""Kiểm tra API. Cần có model.joblib (tạo bằng: uv run python src/save_model.py).

Chạy: uv run pytest
"""

from fastapi.testclient import TestClient

from api import app, threshold

client = TestClient(app)  # gọi API ngay trong Python, không cần bật uvicorn


def make_transaction(**changes):
    """Một giao dịch hợp lệ. Muốn đổi trường nào thì truyền vào, ví dụ Amount=-1."""
    return {"Time": 0, "Amount": 100, "V": [0] * 28, **changes}


def test_valid_transaction():
    response = client.post("/predict", json=make_transaction())
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["probability"] <= 1
    assert body["is_fraud"] == (body["probability"] >= threshold)


def test_rejects_negative_amount():
    response = client.post("/predict", json=make_transaction(Amount=-100))
    assert response.status_code == 422


def test_rejects_missing_v_columns():
    response = client.post("/predict", json=make_transaction(V=[0] * 5))
    assert response.status_code == 422
