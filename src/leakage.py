"""Buổi 3: một mô hình có điểm đẹp đáng ngờ. Tìm feature gây data leakage.

Chạy: uv run python src/leakage.py
"""

import numpy as np
import pandas as pd

from baseline import split
from train import report, train_plain

NEW_FEATURES = ["hour", "log_amount", "amount_count", "amount_risk"]

    
def add_features(df):
    """Thêm bốn feature mới."""
    df = df.copy()
    same_amount = df.groupby("Amount")["Class"]
    df["hour"] = df["Time"] // 3600 % 24  # giờ trong ngày, tính từ giao dịch đầu tiên
    df["log_amount"] = np.log1p(df["Amount"])  # thu nhỏ các số tiền quá lớn
    df["amount_count"] = same_amount.transform("size")  # số giao dịch có cùng số tiền
    df["amount_risk"] = same_amount.transform("mean")  # mức rủi ro của số tiền này
    return df


def evaluate(name, train, val, drop=()):
    """Train trên train, in kết quả trên val. `drop`: danh sách cột muốn bỏ."""
    unused = ["Class", *drop]
    model = train_plain(train.drop(columns=unused), train["Class"])
    report(name, val["Class"], model.predict(val.drop(columns=unused)))


def ablation(train, val):
    """Bỏ thử từng feature mới, mỗi lần đúng một cái, rồi xem điểm thay đổi ra sao."""
    for feature in NEW_FEATURES:
        evaluate(
            name=f"bỏ {feature}",
            train=train,
            val=val,
            drop=[feature]
        )

def fix_amount_risk(train, val):
    """Tính lại amount_risk mà không nhìn đáp án của val."""
    train, val = train.copy(), val.copy()

    # TODO 1: gom train theo "Amount", lấy trung bình "Class" -> bảng tra: số tiền -> mức rủi ro
    bang_tra = train.groupby("Amount")["Class"].mean()

    # TODO 2: tra bảng cho cả train và val bằng df["Amount"].map(bang_tra)
    train["amount_risk"] = train["Amount"].map(bang_tra)
    val["amount_risk"] = val["Amount"].map(bang_tra)

    # TODO 3: số tiền val chưa từng có trong train sẽ ra NaN, thay bằng tỷ lệ gian lận chung của train
    ty_le_chung = train["Class"].mean()
    val["amount_risk"] = val["amount_risk"].fillna(ty_le_chung)

    return train, val


if __name__ == "__main__":
    train, val, _ = split(add_features(pd.read_csv("data/creditcard.csv")))

    evaluate("chưa thêm feature", train, val, drop=NEW_FEATURES)
    evaluate("thêm cả 4 feature", train, val)
    print("---")
    ablation(train, val)
    print("---")
    evaluate("đã sửa amount_risk", *fix_amount_risk(train, val))
