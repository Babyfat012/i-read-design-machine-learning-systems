"""Buổi 8: viết lại phần xử lý dữ liệu bằng PySpark, kết quả phải khớp với pandas.

Cần Java 17. Chạy: uv run python src/spark_pipeline.py
Trong lúc chờ ở cuối, mở http://localhost:4040 để xem job, stage và task.
"""

import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from time_split import load_clean


def big_transactions(df):
    """Các giao dịch có Amount lớn hơn 1000."""
    return df.filter(F.col("Amount") > 1000)


def remove_duplicates(df):
    """Bỏ các dòng giống hệt nhau."""
    return df.dropDuplicates()


def fraud_by_hour(df):
    """Mỗi giờ (0 đến 47) có bao nhiêu giao dịch và bao nhiêu vụ gian lận."""
    df = df.withColumn("hour", F.floor(F.col("Time") / 3600))
    return df.groupBy("hour").agg(
        F.count("*").alias("transactions"),
        F.sum("Class").alias("frauds")
    )


def check(big, clean, hourly):
    """So từng kết quả với pandas."""
    expected = load_clean()
    assert clean.count() == len(expected), "số dòng sau khi bỏ trùng không khớp"
    assert big.count() == (expected["Amount"] > 1000).sum(), "số giao dịch lớn không khớp"

    by_hour = expected.groupby(expected["Time"] // 3600)["Class"].agg(["size", "sum"])
    rows = {r["hour"]: (r["transactions"], r["frauds"]) for r in hourly.collect()}
    assert rows == {int(h): (r["size"], r["sum"]) for h, r in by_hour.iterrows()}, "bảng theo giờ không khớp"
    print("\nKhớp với pandas\n")


if __name__ == "__main__":
    # local[4]: giả lập cụm máy bằng 4 nhân của laptop
    spark = (
        SparkSession.builder.master("local[4]")
        .appName("fraud")
        .config("spark.sql.shuffle.partitions", 8)
        .config("spark.ui.showConsoleProgress", False)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    raw = spark.read.csv("data/creditcard.csv", header=True, inferSchema=True)
    clean = remove_duplicates(raw).cache()  # giữ lại trong bộ nhớ vì dùng nhiều lần
    big = big_transactions(clean)
    hourly = fraud_by_hour(clean)
    check(big, clean, hourly)

    print("Số partition lúc đọc file:", raw.rdd.getNumPartitions())
    print("\n--- Kế hoạch chạy: lọc ---")
    big_transactions(raw).explain()
    print("--- Kế hoạch chạy: đếm theo giờ ---")
    fraud_by_hour(raw).explain()

    if sys.stdin.isatty():
        input("Mở http://localhost:4040 để xem, xong thì bấm Enter để thoát ")
    spark.stop()
