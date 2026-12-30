# Phát hiện giao dịch gian lận

Phân loại một giao dịch là gian lận hay không, trả về xác suất, rồi đặt ngưỡng để báo.

Dự án thực hành khi đọc sách [*Designing Machine Learning Systems*](https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/) (Chip Huyen, O'Reilly, 2022).

| Phần sách | Áp dụng trong repo |
|---|---|
| Chương 4: dữ liệu train, mất cân bằng | `src/baseline.py`, `src/train.py` |
| Chương 5: feature, data leakage | `src/leakage.py`, `src/time_split.py` |
| Chương 6: chọn và đánh giá mô hình | `src/compare.py`, `src/threshold.py`, `src/final_test.py` |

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

## Chạy lại

Tải dữ liệu về `data/creditcard.csv`, rồi:

```bash
uv sync
uv run python src/compare.py      # so sánh mô hình
uv run python src/threshold.py    # chọn ngưỡng theo chi phí
uv run python src/final_test.py   # chấm trên tập test
```
