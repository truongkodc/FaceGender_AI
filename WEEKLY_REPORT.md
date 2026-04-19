# Báo cáo tiến độ 4 tuần - Đề tài FaceGenderAI

## Tuần 1 (12/03 - 17/03): Cài đặt môi trường và khảo sát dữ liệu

### Công việc đã thực hiện
- Cài đặt Python, TensorFlow, scikit-learn, matplotlib, seaborn.
- Thiết lập cấu trúc thư mục dự án.
- Tìm hiểu dataset khuôn mặt trên Kaggle, lựa chọn tập dữ liệu có nhãn giới tính.

### Kết quả
- Môi trường sẵn sàng để chạy pipeline học sâu.
- Xác định định dạng dữ liệu chuẩn dùng cho đề tài: `data/raw/<gender_label>/*.jpg`.

---

## Tuần 2 (18/03 - 22/03): Tiền xử lý dữ liệu + xây dựng CNN cơ bản

### Công việc đã thực hiện
- Xây dựng script `prepare_data.py` để chia dữ liệu Train/Validation/Test theo tỷ lệ 70/15/15.
- Viết module `src/data_pipeline.py`:
  - Thu thập ảnh hợp lệ.
  - Chia dữ liệu có stratify để cân bằng nhãn.
  - Tạo `ImageDataGenerator` có chuẩn hóa và tăng cường ảnh cơ bản.
- Thiết kế mô hình CNN baseline trong `src/model.py`.

### Kết quả
- Dữ liệu được tổ chức nhất quán trong `data/processed`.
- Có mô hình nền tảng để huấn luyện và so sánh.

---

## Tuần 3 (23/03 - 29/03): Huấn luyện mô hình và theo dõi hội tụ

### Công việc đã thực hiện
- Xây dựng script `train.py` để huấn luyện mô hình với callback:
  - `EarlyStopping`
  - `ReduceLROnPlateau`
- Theo dõi Loss/Accuracy qua từng epoch.
- Vẽ đồ thị huấn luyện bằng `src/visualization.py`.

### Kết quả
- Sinh ra mô hình `.keras`, file lịch sử huấn luyện `.json`, biểu đồ Loss/Accuracy.
- Đánh giá được khả năng hội tụ của mô hình baseline.

---

## Tuần 4 (30/03 - 05/04): Đánh giá chi tiết và nâng cao mô hình

### Công việc đã thực hiện
- Xây dựng `evaluate.py` để:
  - Tính test accuracy/loss
  - Sinh classification report
  - Vẽ confusion matrix
- Tích hợp phương pháp nâng cao:
  - Data augmentation mạnh hơn
  - Transfer learning (MobileNetV2) trong `src/model.py`
- Xây dựng `predict.py` để demo dự đoán ảnh mới.

### Kết quả
- Có bộ công cụ đánh giá chi tiết phục vụ báo cáo.
- Có phiên bản mô hình nâng cao để so sánh với baseline.
- Sẵn sàng demo end-to-end cho buổi báo cáo.

---

## Tổng kết

Sau 4 tuần, nhóm đã hoàn thiện pipeline đầy đủ cho đề tài FaceGenderAI:

1. Chuẩn bị dữ liệu.
2. Huấn luyện mô hình CNN cơ bản.
3. Đánh giá định lượng/định tính.
4. Nâng cao bằng transfer learning.
5. Demo dự đoán trên ảnh thực tế.

Hướng phát triển tiếp theo:
- Mở rộng tập dữ liệu đa dạng hơn về độ tuổi/góc chụp/ánh sáng.
- Tối ưu hyperparameter và thử các backbone khác (EfficientNet, ResNet).
- Triển khai ứng dụng giao diện web realtime (Streamlit/Flask).
