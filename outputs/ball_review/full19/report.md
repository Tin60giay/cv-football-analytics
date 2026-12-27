# Đánh giá bóng trên 7 clip, 25/12/2026

Đã sửa lỗi table.gt trùng tên phương thức pandas bằng cách dùng tên cột trong dấu ngoặc vuông. Đã khôi phục 9 tệp dự đoán từ Drive và chạy bổ sung ISSIA trên Colab T4 với weights_only=True. Ô 21–22 notebook 17 là phần khôi phục, bỏ qua ô chấm cũ 19 và không chạy tất cả notebook. Drive lưu trong MyDrive/CVFootball_V8/full19. Script recover_full19.py cần các tệp dự đoán cũ ở đó cùng ZIP dữ liệu trên Drive.

Đủ 10 model × 7 clip × 3 chế độ = 210 dòng. Mỗi model chấm trên 5.250 khung 1920×1080, 4.990 hộp nhãn. Chọn phương án trên game 9, kiểm tra trên game 8. Không loại trừ trùng trận với tập học của các model công khai. Chỉ dùng làm so sánh nội bộ.

| Model | AP50 hộp | F1 gốc | F1 Vit05 | F1 Vit12 | Vit05 game 9 | Vit05 game 8 |
|---|---:|---:|---:|---:|---:|---:|
|Boxer|38.28|74.81|78.10|76.97|78.20|77.97|
|SN-opt|49.47|75.35|77.08|77.39|77.97|75.92|
|SN|43.30|76.46|76.72|77.17|77.27|75.98|
|V8|51.35|73.42|75.99|76.08|74.30|78.23|
|P2 epoch 8|50.84|72.22|73.01|73.04|71.65|74.87|
|Box2BoxCam|45.28|62.78|63.96|65.42|61.55|67.10|
|ISSIA|21.67|46.49|53.13|51.59|50.39|56.54|
|Roboflow|19.20|49.57|51.46|52.37|49.41|54.34|
|Jolif|15.79|47.07|49.14|48.76|45.65|53.99|
|YOLOv9|0.11|37.58|43.75|40.73|44.94|42.18|

F1 tính gộp theo tổng số khớp tâm trong 8 px, tối đa một dự đoán/khung, giữ mọi GT kể cả hai bóng. Chưa xác định bóng thi đấu. Gốc chọn điểm cao nhất từ 0,12. Vit05 và Vit12 lấy tối đa 5 ứng viên từ 0,025, Viterbi với tham số 0,05 hoặc 0,12, nội suy tối đa 6 khung và vận tốc dưới 40 px/khung. AP50 dùng IoU 0,5, 101 mức recall từ dự đoán đã lọc 0,025, tính trên cả 7 clip và lặp lại trong CSV, không phải AP riêng từng clip. Roboflow chia 4 ô đầu vào 640 và lọc trùng IoU 0,5. Các model khác dùng 1280.

Boxer Vit05 dẫn đầu game 9, lợi thế so với V8 không lặp lại ở game 8. V8 đủ cạnh tranh khi cần chạy một detector. Chưa đổi cấu hình sản phẩm. Xem ../hf.md và ../github.md về trọng số. Không có checkpoint xác minh được cho MOT4MOT.
