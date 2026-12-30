"""Buổi 3: chia ngẫu nhiên và chia theo thời gian cho điểm khác nhau thế nào?

Chạy: uv run python src/time_split.py
"""

import pandas as pd

from baseline import split
from leakage import evaluate


def load_clean():
    """Đọc dữ liệu và bỏ các dòng trùng lặp, TRƯỚC khi chia."""
    df = pd.read_csv("data/creditcard.csv")
    df = df.drop_duplicates()
    return df


def split_by_time(df):
    """60% giao dịch sớm nhất làm train, 20% kế tiếp làm val, 20% muộn nhất làm test."""
    # Sắp xếp tăng dần theo thời gian (sớm nhất lên đầu)
    df = df.sort_values("Time").reset_index(drop=True)

    n = len(df)
    moc_60 = int(n * 0.6)
    moc_80 = int(n * 0.8)

    train = df.iloc[:moc_60]
    val = df.iloc[moc_60:moc_80]
    test = df.iloc[moc_80:]

    return train, val, test


def check(df, train, val, test):
    assert not df.duplicated().any(), "vẫn còn dòng trùng"
    assert len(train) + len(val) + len(test) == len(df), "mất hoặc thừa dòng"
    assert abs(len(train) / len(df) - 0.6) < 0.001, "train phải là 60%"
    assert abs(len(val) / len(df) - 0.2) < 0.001, "val phải là 20%"
    assert train["Time"].max() <= val["Time"].min(), "train phải diễn ra trước val"
    assert val["Time"].max() <= test["Time"].min(), "val phải diễn ra trước test"
    print("Chia theo thời gian đúng")


if __name__ == "__main__":
    df = load_clean()
    train, val, test = split_by_time(df)
    check(df, train, val, test)

    for name, part in [("train", train), ("val", val), ("test", test)]:
        hours = part["Time"] / 3600
        print(
            f"{name:5} giờ {hours.min():4.1f} đến {hours.max():4.1f}, "
            f"{part['Class'].sum():3} gian lận ({part['Class'].mean():.2%})"
        )

    random_train, random_val, _ = split(df)
    evaluate("chia ngẫu nhiên", random_train, random_val)
    evaluate("chia theo thời gian", train, val)
