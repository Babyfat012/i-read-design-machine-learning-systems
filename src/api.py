"""Buổi 5: API nhận một giao dịch, trả về xác suất gian lận và có báo hay không.

Chạy: uv run uvicorn api:app --app-dir src
Thử:  mở http://127.0.0.1:8000/docs
"""

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, FiniteFloat

# Nạp một lần lúc khởi động, không nạp lại cho mỗi request
artifact = joblib.load("model.joblib")
model, threshold, columns = artifact["model"], artifact["threshold"], artifact["columns"]
model.n_jobs = 1  # mỗi request chỉ có 1 giao dịch: 1 nhân nhanh hơn 6 nhân, xem latency.py

app = FastAPI(title="Fraud detection")


class Transaction(BaseModel):
    """Dữ liệu sai kiểu, thiếu cột hoặc số tiền âm sẽ bị từ chối với mã 422."""

    Time: FiniteFloat = Field(ge=0)
    Amount: FiniteFloat = Field(ge=0)
    V: list[FiniteFloat] = Field(min_length=28, max_length=28)  # V1 đến V28


def to_row(tx: Transaction) -> dict:
    """Đổi giao dịch thành dict: tên cột -> giá trị."""
    return {"Time": tx.Time, "Amount": tx.Amount, **{f"V{i}": v for i, v in enumerate(tx.V, start=1)}}


@app.post("/predict")
def predict(tx: Transaction) -> dict:
    # Cột phải đúng thứ tự như lúc train
    df = pd.DataFrame([to_row(tx)], columns=columns)

    probability = float(model.predict_proba(df)[0, 1])

    return {"probability": probability, "is_fraud": probability >= threshold}
