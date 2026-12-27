# Ablation Study vòng 2 — theo dõi bóng ngoại tuyến

**Quyết định.** Chưa đổi bản đang dùng. KIB thắng trên game 9 nhưng không duy trì lợi thế ở game 8. KI là đối chứng bỏ B, có thể thử trên trận mới. Không dùng game 8 để chọn lại. Tất cả kết quả nội bộ, chưa xác minh khả năng trùng nguồn huấn luyện của các checkpoint và không đo kiểm soát bóng.

## Thiết kế

Tái dùng tọa độ Boxer và V8 từ Colab full19, track người V8 C+V và affine sparseOptFlow của ablation7. Không chạy detector, không train hoặc sửa nhãn. So khớp từng tọa độ bản tắt cả 7 với boxer20/Both new trước khi chấp nhận số liệu. Mỗi clip 750 khung, 25 fps, 1920×1080. 128 tổ hợp nhị phân × 7 clip = 896 lượt. Chọn theo F1 gộp game 9 (151,157,163,170), khóa winner.txt trước khi tính game 8 (136,139,145). Cả hai trận đã được xem trước đó. Đánh giá tâm bóng trong 8 px, mỗi khung dự đoán tối đa một tâm, mọi hộp thật đều vào mẫu số. F1 = 200 × số khung khớp / (số dự đoán + số hộp thật). 5.250 khung và 4.990 hộp. Không có khoảng tin cậy độc lập với chỉ hai trận.

|Cấu hình|Game 9|Game 8|Gộp|Khớp / dự đoán|
|---|---:|---:|---:|---:|
|Hiện tại V8 + Boxer|78,74|81,48|79,90|3942 / 4877|
|KIB được chọn|81,61|77,37|79,79|3905 / 4798|
|KI đối chứng bỏ B|79,23|81,64|80,25|3956 / 4869|
|Bật tất cả|80,43|76,36|78,71|3793 / 4648|

## Ảnh hưởng từng kỹ thuật

Mỗi hiệu ứng là trung bình 64 cặp bật trừ tắt, giữ sáu biến khác giống nhau, đơn vị điểm phần trăm F1. Cột cuối là F1 khi chỉ bật kỹ thuật đó trên nền cũ.

|Mã và triển khai|Game 9|Game 8|Gộp|Bật riêng|
|---|---:|---:|---:|---:|
|A thay trọng số hợp nhất theo đồng thuận và tần suất Boxer trong 25 khung|+0,19|+1,17|+0,61|79,82|
|V lọc điểm cô lập nếu không có hàng xóm trong 45 px|−0,37|−1,95|−1,04|78,40|
|K Kalman vận tốc hằng và làm mượt ngược RTS trên đoạn liên tục|+0,26|+0,11|+0,19|80,21|
|C tích lũy affine camera, chọn quỹ đạo trong tọa độ ổn định rồi đổi về ảnh|−0,71|−1,36|−0,99|78,59|
|I nội suy tối đa 10 khung, kiểm tra vận tốc hai đầu, dùng Hermite khi phù hợp|+0,29|+0,37|+0,33|79,97|
|R chấm lại điểm theo tính liên tục của ba khung cạnh nhau|−0,11|−0,47|−0,26|79,39|
|B ưu tiên ứng viên gần chân người, giảm trọng số điểm tĩnh xa người|+2,00|−2,88|−0,08|79,37|

C chỉ bật/tắt ổn định tọa độ trong bộ chọn đường và nội suy. R và B dùng vị trí đã bù khi tính đặc trưng riêng. V là quy tắc loại điểm cô lập, B là quy tắc gần đúng, chưa có nhãn bóng thi đấu. Lọc V không học trực tiếp trạng thái che khuất.

## Phân tích

|Clip|Hiện tại|KIB|KI|
|---|---:|---:|---:|
|151|94,39|94,52|94,52|
|157|80,89|81,51|81,43|
|163|78,32|80,29|79,65|
|170|59,30|67,73|59,30|
|136|68,45|55,98|68,85|
|139|89,15|89,99|89,58|
|145|86,67|86,23|86,23|

170 có 150 khung thiếu nhãn bóng. KIB dự đoán ở 66 khung trong số đó thay vì 145, tăng số khớp từ 397 lên 424. Không coi mọi khung trống nhãn là bóng ngoài hình. 136 có 81 khung chứa hai bóng. ID 12 phía sau lưới giảm từ 455 xuống 364 khớp, ID 25 gần thủ môn tăng 19 lên 29. Cần gán nhãn bóng thi đấu và tình trạng bóng chết để đánh giá đúng. Nội suy toàn tập từ 129/248 lên 128/245 khớp ở KIB, chưa đạt 70%.

## Tái lập

Chạy study.py từ môi trường dự án rồi render.py. scores.csv ghi toàn bộ 128 cấu hình, clips.csv ghi số đếm, paired.csv chứa 448 cặp. Các tệp npz chứa x,y,cờ nội suy theo cấu hình. Video minh họa 5 giây mỗi clip, chọn đoạn có nhiều khác biệt về khớp hoặc có dự đoán nhất giữa bản cũ và KIB. Vùng zoom dùng nhãn ID đầu để định tâm, không sử dụng nhãn khi suy luận. Thời gian đoạn ghi trong windows.csv. Các điểm trên video tính cả clip.
