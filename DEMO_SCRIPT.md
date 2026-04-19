# Kịch bản chạy demo FaceGenderAI (5-7 phút)

## 0) Chuẩn bị trước giờ báo cáo

```bash
cd /home/khangpham69/Documents/vscode_projects/PythonProjects/python_for_ai
source .venv/bin/activate
```

---

## 1) Mở đầu (30-45 giây)

**Bạn nói:**
> "Đề tài của nhóm em là FaceGenderAI - hệ thống phân loại giới tính dựa trên khuôn mặt. 
Pipeline gồm 4 bước: chuẩn bị dữ liệu, huấn luyện CNN, đánh giá mô hình, và dự đoán ảnh mới."

---

## 2) Chạy demo end-to-end bằng 1 lệnh (1-2 phút)

**Bạn chạy lệnh:**

```bash
python run_demo.py --epochs 3 --images-per-class 40 --img-size 96 --batch-size 8
```

**Bạn nói trong lúc chạy:**
- Bước 1: hệ thống tự tạo dữ liệu demo giả lập (female/male).
- Bước 2: tự chia train/val/test.
- Bước 3: train mô hình baseline CNN.
- Bước 4: đánh giá và tạo confusion matrix.
- Bước 5: dự đoán thử 1 ảnh mẫu.

---

## 3) Trình bày kết quả (2 phút)

Sau khi lệnh chạy xong, mở các file sau để trình bày:

1. `outputs/demo/figures/baseline_training_history.png`  
   -> giải thích đồ thị Loss/Accuracy.
2. `outputs/demo/figures/baseline_confusion_matrix.png`  
   -> giải thích khả năng phân biệt từng lớp.
3. `outputs/demo/metrics_baseline.json`  
   -> nêu test accuracy.
4. `outputs/demo/demo_prediction.json`  
   -> minh họa kết quả dự đoán 1 ảnh cụ thể.

---

## 4) Chốt phần demo (45-60 giây)

**Bạn nói:**
> "Trong phạm vi 4 tuần, nhóm em đã hoàn thiện pipeline huấn luyện và đánh giá mô hình. 
Ngoài baseline CNN, hệ thống còn có hướng nâng cao bằng transfer learning để cải thiện độ chính xác trên dữ liệu thật."

---

## 5) Phương án dự phòng nếu máy chậm

Nếu máy yếu, dùng cấu hình nhẹ hơn:

```bash
python run_demo.py --epochs 1 --images-per-class 20 --img-size 96 --batch-size 8
```

---

## 6) Câu trả lời nhanh khi GV hỏi

- **Vì sao dùng CNN?**  
  Vì CNN trích xuất đặc trưng không gian ảnh tốt, phù hợp bài toán phân loại khuôn mặt.

- **Vì sao thêm transfer learning?**  
  Giúp tận dụng tri thức từ mô hình pretrained, hội tụ nhanh hơn và thường chính xác hơn trên dữ liệu thực tế.

- **Hạn chế hiện tại?**  
  Dữ liệu demo là giả lập; khi triển khai thật cần dataset đa dạng hơn về ánh sáng, góc chụp, độ tuổi.
