"""Buổi 4: cho vài mô hình thi đấu trên cùng một tập validation, chia theo thời gian.

Chạy: uv run python src/compare.py
"""

import time

from sklearn.ensemble import RandomForestClassifier  # dùng ở TODO
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier  # dùng ở TODO

from time_split import load_clean, split_by_time
from train import report, with_scaler


def build_models():
    """Trả về dict: tên -> mô hình chưa train."""
    return {
        "logistic regression": with_scaler(LogisticRegression(max_iter=1000)),
        "cây 4 tầng": DecisionTreeClassifier(max_depth=4, random_state=42),
        "cây không giới hạn": DecisionTreeClassifier(random_state=42),
        "rừng 50 cây": RandomForestClassifier(
            n_estimators=50,
            min_samples_leaf=2,
            n_jobs=6,
            random_state=42
        ),
    }


if __name__ == "__main__":
    train, val, _ = split_by_time(load_clean())
    X_train, y_train = train.drop(columns="Class"), train["Class"]
    X_val, y_val = val.drop(columns="Class"), val["Class"]

    for name, model in build_models().items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        print(f"\n{name} (train mất {time.perf_counter() - start:.1f} giây)")
        report("  trên train", y_train, model.predict(X_train))
        report("  trên validation", y_val, model.predict(X_val))
