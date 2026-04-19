# FaceGenderAI - Hệ thống phân loại giới tính dựa trên khuôn mặt

Project này được thiết kế bám sát tiến độ 4 tuần nhóm bạn đã thực hiện để phục vụ báo cáo nhanh.

## 1) Mục tiêu

- Phân loại giới tính từ ảnh khuôn mặt (2 lớp ví dụ: `female`, `male`).
- Có pipeline đầy đủ: chuẩn bị dữ liệu -> huấn luyện -> đánh giá -> dự đoán ảnh mới.
- Có cả mô hình **CNN cơ bản** và phương án **nâng cao (Transfer Learning - MobileNetV2)**.

---

## 2) Cấu trúc thư mục

```text
FaceGenderAI/
├── data/
│   ├── raw/                 # dữ liệu gốc: data/raw/<label>/*.jpg
│   └── processed/           # dữ liệu sau khi chia train/val/test (tự tạo)
├── outputs/                 # mô hình, biểu đồ, metrics (tự tạo)
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py     # chia dữ liệu + tạo data generator + augmentation
│   ├── model.py             # baseline CNN + transfer learning model
│   ├── utils.py             # hàm tiện ích (seed, json, tạo thư mục)
│   └── visualization.py     # vẽ đồ thị loss/accuracy
├── prepare_data.py          # script chia dữ liệu train/val/test
├── train.py                 # script huấn luyện
├── evaluate.py              # script đánh giá chi tiết + confusion matrix
├── predict.py               # script dự đoán 1 ảnh mới
├── make_demo_dataset.py     # tạo dữ liệu giả lập để demo nhanh
├── run_demo.py              # chạy end-to-end demo chỉ với 1 lệnh
├── requirements.txt
└── WEEKLY_REPORT.md         # tóm tắt nội dung theo 4 tuần để báo cáo
```

---

## 3) Cài đặt môi trường

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 4) Chạy demo nhanh (khuyến nghị cho buổi báo cáo)

Nếu bạn chưa kịp tải dataset Kaggle, có thể chạy demo end-to-end bằng dữ liệu giả lập:

```bash
python run_demo.py --epochs 5 --images-per-class 80 --img-size 128 --batch-size 16
```

Kết quả sẽ nằm trong `outputs/demo/`:
- `outputs/demo/models/baseline_demo_model.keras`
- `outputs/demo/figures/baseline_training_history.png`
- `outputs/demo/figures/baseline_confusion_matrix.png`
- `outputs/demo/metrics_baseline.json`
- `outputs/demo/demo_prediction.json`

> Mẹo để demo nhanh hơn trên máy yếu: `--epochs 3 --images-per-class 40 --img-size 96`.

---

## 5) Chuẩn bị dữ liệu

Đặt dữ liệu theo dạng:

```text
data/raw/
├── female/
│   ├── img1.jpg
│   └── ...
└── male/
    ├── img2.jpg
    └── ...
```

Chạy chia dữ liệu:

```bash
python prepare_data.py --raw-dir data/raw --processed-dir data/processed
```

Kết quả: tạo `data/processed/train|val|test` và file thống kê `outputs/split_stats.json`.

---

## 6) Huấn luyện mô hình

### 5.1 Baseline CNN (phù hợp tuần 2-3)

```bash
python train.py --model-type baseline --epochs 20 --img-size 128 --batch-size 32
```

### 5.2 Transfer Learning (nâng cao - tuần 4)

```bash
python train.py --model-type transfer --epochs 15 --img-size 128 --batch-size 32 --learning-rate 0.0005
```

Kết quả sau train nằm trong `outputs/`:
- `outputs/models/*.keras`
- `outputs/history_*.json`
- `outputs/metrics_*.json`
- `outputs/figures/*training_history.png`

---

## 7) Đánh giá mô hình

```bash
python evaluate.py \
  --processed-dir data/processed \
  --model-path outputs/models/baseline_gender_model.keras \
  --name baseline_eval
```

Sinh ra:
- `outputs/baseline_eval_summary.json`
- `outputs/figures/baseline_eval_confusion_matrix.png`

---

## 8) Dự đoán ảnh mới

```bash
python predict.py \
  --model-path outputs/models/baseline_gender_model.keras \
  --image-path path/to/test_face.jpg \
  --metrics-path outputs/metrics_baseline.json
```

---

## 9) Gợi ý demo khi báo cáo

1. Trình bày pipeline dữ liệu (raw -> processed).
2. Show đồ thị Loss/Accuracy theo epochs.
3. Show confusion matrix.
4. Chạy dự đoán realtime 1 ảnh mẫu bằng `predict.py`.
