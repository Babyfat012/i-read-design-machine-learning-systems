"""Buổi 6: cảnh báo khi dữ liệu mới lệch so với dữ liệu lúc train (drift).

Chạy: uv run python src/drift.py
"""

from scipy.stats import ks_2samp

from time_split import load_clean, split_by_time

THRESHOLD = 0.1  # lệch quá mức này thì báo


def simulate_tet(df):
    """Giả lập gần Tết: mọi số tiền tăng gấp 3."""
    df = df.copy()  # sửa trên bản sao, không đụng dữ liệu gốc
    df["Amount"] = df["Amount"] * 3
    return df


def drift_score(old, new):
    """Độ lệch giữa hai cột số: 0 là giống hệt, 1 là khác hoàn toàn."""
    return float(ks_2samp(old, new).statistic)


def find_drift(old, new):
    """Trả về dict {tên cột: độ lệch}, chỉ gồm các cột lệch quá THRESHOLD."""
    alerts = {}
    for column in old.columns.drop(["Time", "Class"]):  # Time luôn tăng nên bỏ
        score = drift_score(old[column], new[column])
        if score > THRESHOLD:
            alerts[column] = score
    return alerts


def report(name, alerts):
    print(f"\n{name}: {'CẢNH BÁO' if alerts else 'im lặng'}, {len(alerts)} cột lệch")
    for column, score in sorted(alerts.items(), key=lambda item: -item[1])[:5]:
        print(f"  {column:7} {score:.2f}")


if __name__ == "__main__":
    assert drift_score([1, 2, 3], [1, 2, 3]) == 0
    assert drift_score([1, 2, 3], [7, 8, 9]) == 1

    train, val, _ = split_by_time(load_clean())
    # Xáo train rồi chia đôi: hai nửa cùng một khoảng thời gian nên phải giống nhau
    shuffled = train.sample(frac=1, random_state=42)
    half = len(shuffled) // 2
    old, normal = shuffled.iloc[:half], shuffled.iloc[half:]

    report("Ngày thường", find_drift(old, normal))
    report("Gần Tết (giả lập)", find_drift(old, simulate_tet(normal)))
    report("Validation (dữ liệu thật, muộn hơn)", find_drift(old, val))
