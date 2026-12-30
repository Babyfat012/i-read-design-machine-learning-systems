"""Buổi 2: đo mô hình "luôn đoán không gian lận".

Chạy: uv run python src/baseline.py
"""

import pandas as pd
from sklearn.model_selection import train_test_split  # dùng ở TODO 2


def recall_precision(y_true, y_pred):
    """Trả về (recall, precision). Nhãn 1 = gian lận, 0 = bình thường."""
    # TODO 1: đếm ba con số, rồi tính recall và precision.
    #   ca_trong_luoi = số giao dịch bị báo VÀ gian lận thật
    #   ca_ngoai_ho   = tổng số gian lận thật
    #   thu_trong_luoi = tổng số giao dịch bị báo
    # Lưới rỗng (thu_trong_luoi == 0) thì cho precision = 0.0
    ca_trong_luoi = 0
    ca_ngoai_ho = 0
    thu_trong_luoi = 0

    for yt, yp in zip(y_true, y_pred):
        if yt == 1:
            ca_ngoai_ho += 1
        if yp == 1:
            thu_trong_luoi += 1
        if yt == 1 and yp == 1:
            ca_trong_luoi += 1

    # Tính recall
    if ca_ngoai_ho > 0:
        recall = ca_trong_luoi / ca_ngoai_ho
    else:
        recall = 0.0

    # Tính precision
    if thu_trong_luoi > 0:
        precision = ca_trong_luoi / thu_trong_luoi
    else:
        precision = 0.0

    return (recall, precision)

def split(df):
    """Chia thành (train, val, test) theo tỷ lệ 60/20/20."""
    # TODO 2: gọi train_test_split hai lần. Vì hàm train_test_split mỗi lần chỉ cắt một bảng làm 2 phần, nên ta phải cắt 2 lần.
    # Lần 1: tách 20% làm test, còn lại 80% (train_val)
    train_val, test = train_test_split(
        df,
        test_size=0.2,
        stratify=df["Class"],
        random_state=42
    )

    # Dùng stratify để mỗi phần có tỷ lệ gian lận như nhau, và random_state=42.
    # Lần 2: từ 80% còn lại, tách 1/4 (tức 0.25) ra làm val -> 0.25 * 80% = 20%
    train, val = train_test_split(
        train_val,
        test_size=0.25,
        stratify=train_val["Class"],
        random_state=42
    )

    return train, val, test


def check():
    """Kiểm tra bằng bài lưới A: hồ 100 cá, lưới 200 thứ, trong đó 80 cá."""
    y_true = pd.Series([1] * 100 + [0] * 9900)
    y_pred = pd.Series([1] * 80 + [0] * 20 + [1] * 120 + [0] * 9780)
    assert recall_precision(y_true, y_pred) == (0.8, 0.4)
    assert recall_precision(y_true, y_pred * 0) == (0.0, 0.0)
    print("TODO 1 đúng")


if __name__ == "__main__":
    check()

    df = pd.read_csv("data/creditcard.csv")
    parts = dict(zip(["train", "val", "test"], split(df)))
    assert sum(len(p) for p in parts.values()) == len(df)
    for name, part in parts.items():
        print(f"{name:5} {len(part):7} giao dịch, {part['Class'].sum():3} gian lận")
        assert abs(len(part) / len(df) - (0.6 if name == "train" else 0.2)) < 0.001
        assert abs(part["Class"].mean() - df["Class"].mean()) < 0.0001
    print("TODO 2 đúng")

    y_val = parts["val"]["Class"]
    y_pred = y_val * 0  # luôn đoán "không gian lận"
    recall, precision = recall_precision(y_val, y_pred)
    print(f"accuracy={(y_val == y_pred).mean():.4f} recall={recall} precision={precision}")
