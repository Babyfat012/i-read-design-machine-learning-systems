# Phát hiện giao dịch gian lận

Phân loại một giao dịch là gian lận hay không, trả về xác suất, rồi đặt ngưỡng để báo.

Dự án thực hành khi đọc sách [*Designing Machine Learning Systems*](https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/) (Chip Huyen, O'Reilly, 2022).

| Phần sách | Áp dụng trong repo |
|---|---|
| Chương 4: dữ liệu train, mất cân bằng | `src/baseline.py`, `src/train.py` |
| Chương 5: feature, data leakage | `src/leakage.py`, `src/time_split.py` |
| Chương 6: chọn và đánh giá mô hình | `src/compare.py`, `src/threshold.py`, `src/final_test.py` |
| Chương 7: phục vụ dự đoán | `src/save_model.py`, `src/api.py`, `src/latency.py` |
| Chương 8: drift và giám sát | `src/drift.py`, `src/drift_model.py` |
| Chương 9: train lại, thử nghiệm trên thực tế | `src/ab_test.py` |
| Ngoài sách | `src/spark_pipeline.py`, `src/cluster.py`, `src/regression.py` |

## Dữ liệu và hạn chế

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284.807 giao dịch trong 2 ngày, 492 vụ gian lận (0,17%). Sau khi bỏ 1.081 dòng trùng còn 283.726 giao dịch, 473 vụ.

- Đây là giao dịch thẻ, không phải ví điện tử.
- Các cột V1–V28 đã ẩn danh bằng PCA nên khó giải thích.
- Chỉ có 2 ngày dữ liệu và ít vụ gian lận, nên recall trên validation (57 vụ) dao động tới khoảng ±13%.

## Cách đánh giá

- Bỏ dòng trùng rồi mới chia, để bản sao không nằm ở cả hai tập.
- Chia theo thời gian 60/20/20 (train, validation, test): học quá khứ, đoán tương lai.
- Chọn mô hình và ngưỡng trên validation. Tập test chỉ dùng một lần ở cuối.
- Chi phí giả định: sót một vụ mất 2 triệu đồng, báo nhầm một khách tốn 50 nghìn đồng.

## Kết quả trên validation

| Mô hình | Ngưỡng | Bắt được | Báo nhầm | Thiệt hại |
|---|---|---|---|---|
| Logistic regression | 0,50 | 27/57 | 16 | 60,80 triệu |
| Logistic regression | 0,05 | 46/57 | 65 | 25,25 triệu |
| Cây 4 tầng | 0,05 | 41/57 | 8 | 32,40 triệu |
| Random forest (50 cây) | 0,50 | 36/57 | 2 | 42,10 triệu |
| **Random forest (50 cây)** | **0,11** | **45/57** | **29** | **25,45 triệu** |

## Lựa chọn: random forest, ngưỡng 0,11

- **Lý do:** thiệt hại ngang logistic regression nhưng báo nhầm ít hơn một nửa (29 so với 65 khách). Mô hình dạng cây tự học được tổ hợp các dấu hiệu, thuận lợi hơn khi sau này thêm feature.
- **Cái giá phải trả:** khó giải thích cho business vì sao một giao dịch bị báo, và train lâu hơn (khoảng 8 giây so với 0,5 giây).
- **Khi nào xem lại:** khi chi phí thật khác giả định, hoặc khi bắt buộc phải giải thích từng quyết định.

## Kết quả cuối trên tập test

Chạy một lần, sau khi đã chốt mô hình và ngưỡng.

| Tập | Recall | Precision | Bắt được | Báo nhầm | Thiệt hại |
|---|---|---|---|---|---|
| Validation | 78,9% | 60,8% | 45/57 | 29 | 25,45 triệu |
| **Test** | **77,0%** | **69,5%** | **57/74** | **25** | **35,25 triệu** |

- Recall gần bằng validation, chênh lệch nằm trong mức dao động (khoảng ±12% với 74 vụ).
- Nếu không có mô hình, 74 vụ gây thiệt hại 148 triệu; dùng mô hình còn 35,25 triệu, giảm khoảng 76% (theo chi phí giả định).

## API

`POST /predict` nhận một giao dịch, trả về xác suất gian lận và có báo hay không. Dữ liệu sai (số tiền âm, thiếu cột) bị từ chối với mã 422.

Thời gian trả lời một giao dịch, đo 500 lần trên laptop, gửi lần lượt và chưa tính mạng:

| Số nhân CPU mỗi giao dịch | p50 | p99 |
|---|---|---|
| 6 | 14,0 ms | 15,6 ms |
| **1 (đang dùng)** | **4,3 ms** | **6,3 ms** |

Chấm một giao dịch là việc rất nhỏ, nên chi phí chia việc cho 6 nhân lớn hơn phần thời gian tiết kiệm được.

## Theo dõi drift

`src/drift.py` so từng cột của dữ liệu mới với dữ liệu train bằng KS (0 là giống hệt, 1 là khác hoàn toàn), lệch quá 0,1 thì báo. Mức 0,1 là tự chọn.

| Dữ liệu mới | Số cột lệch |
|---|---|
| Nửa còn lại của train | 0 |
| Giả lập số tiền gấp 3 | 1 (`Amount`) |
| Validation, muộn hơn train | 15 |

- **Dữ liệu lệch không có nghĩa là mô hình hỏng:** khi số tiền gấp 3, mô hình vẫn bắt 45/57 vụ, báo nhầm 27 so với 29.
- **Hạn chế:** chỉ nhìn đầu vào nên có thể bỏ sót concept drift, khi kẻ gian đổi chiêu mà giao dịch trông vẫn bình thường. Hệ thống thật cần chấm lại mô hình trên các vụ đã xác minh.

## Train lại và A/B test

So mô hình cũ (train trên 40% dữ liệu sớm nhất) với mô hình mới (60%), chấm trên validation:

| So sánh | Mô hình cũ | Mô hình mới |
|---|---|---|
| Cùng ngưỡng 0,11 | 27,60 triệu | 25,45 triệu |
| Mỗi mô hình một ngưỡng tốt nhất | 25,50 triệu | 25,45 triệu |

- **Kết luận:** chưa đủ bằng chứng để thay. Ngưỡng 0,11 vốn được chọn cho mô hình mới; so công bằng thì hai bên gần bằng nhau, kể cả khi train lại với 2 hạt giống ngẫu nhiên khác.
- **A/B test giả lập 1.000 lần (cùng ngưỡng 0,11):** mô hình mới chỉ thắng 60% số lần, trong khi mô hình cũ đấu với chính nó thắng 50%. Với 57 vụ gian lận, một lần A/B test gần như tung đồng xu.
- **Nếu triển khai:** chạy shadow để gom thêm vụ gian lận, rồi canary, tăng dần tỷ lệ giao dịch.

## Pipeline PySpark

`src/spark_pipeline.py` viết lại bước bỏ dòng trùng, lọc và đếm gian lận theo giờ bằng PySpark, rồi kiểm tra kết quả khớp với pandas. Chạy trên một laptop (`local[4]`); dữ liệu này nhỏ, pandas đã đủ, nên phần này là để học Spark.

- **Shuffle:** đếm theo giờ phải gom dữ liệu giữa các partition. Nhờ đếm trước ở từng partition, chỉ cần gửi 51 dòng thay vì 284.807.
- **Data skew:** chia 8 partition theo `Class` thì một partition ôm 283.253 trên 283.726 dòng.

## Phân cụm và dự đoán số tiền

**K-means, 6 nhóm, không dùng `Class`:** tỷ lệ gian lận chung là 0,20%.

| | Nhóm có tỷ lệ gian lận cao nhất |
|---|---|
| Chưa scale | 0,41% |
| Đã scale | 81,48% (176 trên 216 giao dịch) |

K = 6 được chọn sau khi đã xem đáp án, và 1 trong 6 lần thử hạt giống ngẫu nhiên không ra nhóm này. Kết quả chỉ nên dùng để gợi ý giao dịch cần kiểm tra.

**Dự đoán `Amount` từ V1–V28, chấm trên validation:**

| | MAE | RMSE |
|---|---|---|
| Luôn đoán trung bình | 109,2 | 263,9 |
| Linear regression | 24,6 | 102,6 |
| Linear regression, ép số âm về 0 | 20,9 | 98,6 |

RMSE cao hơn MAE nhiều vì có một số ít lần đoán lệch rất xa, lần nặng nhất lệch khoảng 7.600.

## Chạy lại

Tải dữ liệu về `data/creditcard.csv`, rồi:

```bash
uv sync
uv run python src/compare.py      # so sánh mô hình
uv run python src/threshold.py    # chọn ngưỡng theo chi phí
uv run python src/final_test.py   # chấm trên tập test
uv run python src/save_model.py   # lưu mô hình cho API
uv run uvicorn api:app --app-dir src   # chạy API, thử ở http://127.0.0.1:8000/docs
uv run pytest                     # cần model.joblib
uv run python src/latency.py      # đo p50, p99
uv run python src/drift.py        # cảnh báo drift
uv run python src/drift_model.py  # mô hình khi số tiền gấp 3
uv run python src/ab_test.py      # so mô hình cũ và mới
uv run python src/spark_pipeline.py  # cần Java 17
uv run python src/cluster.py      # phân cụm
uv run python src/regression.py   # dự đoán số tiền
```
