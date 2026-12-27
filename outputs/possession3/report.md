# Vòng 3 — Kiểm soát bóng trên 7 clip SoccerNet

## Kết luận thử nghiệm

Chọn mask 126 (P2 + P3 + P4 + P5 + P6 + P7) để xem lại offline. V1 là mask 0. Cả 128 cấu hình dùng cùng track V8 YOLO26m C+V và bóng V8 + Boxer KI. Đã so khớp V1 từng khung về đội, ID và trạng thái với CSV cũ. Không thay detector, không train lại. P2 trong vòng này là bán kính thích ứng.

| Tập | Macro-F1 V1 → V2 | F1 A | F1 B | F1 tranh chấp | Gán sai khi chết V1 → V2 |
|---|---|---|---|---|---|
| Game 9 chọn cấu hình | 49,56 → 61,08 | 65,60 → 74,07 | 70,59 → 79,17 | 12,50 → 30,00 | 20 → 22 trên 52 |
| Game 8 kiểm tra nội bộ | 32,46 → 42,37 | 47,37 → 48,78 | 50,00 → 53,33 | 0 → 25,00 | 0 → 7 trên 38 |

Đơn vị F1 là %. Gộp các mốc trong từng game trước khi tính trung bình đều F1 của A, B và tranh chấp. Không lấy trung bình điểm clip vì có clip thiếu hẳn một lớp. Nhãn A/B là quy ước màu trong clip. Không cộng thời gian A hoặc B xuyên trận để suy ra quyền kiểm soát của một CLB.

## Thí nghiệm

Chạy đủ 128 tổ hợp × 7 clip, 750 khung/clip, 25 fps. Tối đa hóa macro-F1 game 9. Nếu hòa, ưu tiên ít lỗi bóng chết, ít nhầm A sang B hoặc ngược lại, ít kỹ thuật rồi mã nhỏ. Mask 127 bằng điểm 126. Game 8 chỉ dùng kiểm tra sau khi ghi winner.txt. Các trận đã xem, không phải đánh giá mù.

| Mã | Kỹ thuật thử | F1 khi chỉ thêm kỹ thuật vào V1 trên game 9 | F1 khi bỏ kỹ thuật khỏi bản đủ 7 |
|---|---|---:|---:|
| P1 | Bỏ chuyển đội ngắn dưới 5 khung khi cách lượt trước dưới 12 khung | 50,10 | 61,08 |
| P2 | Điều chỉnh bán kính theo tốc độ bóng chia chiều cao hộp người | 52,77 | 60,72 |
| P3 | Lọc chạm theo tốc độ và gia tốc ảnh sau bù camera | 50,61 | 59,80 |
| P4 | Nối hai đầu cùng đội, xét độ thẳng quỹ đạo, tối đa 90 khung trống khi chuyền | 51,19 | 57,58 |
| P5 | So khoảng cách đối thủ hai đội và nối tranh chấp ngắn khi đổi đội | 54,72 | 57,34 |
| P6 | Viterbi bốn trạng thái A, B, tranh chấp, chưa rõ | 48,02 | 59,45 |
| P7 | Hiệu chỉnh thủ môn thủ công bằng màu áo và ID track trong từng clip | 50,27 | 59,49 |

P5 và P4 có đóng góp lớn khi bỏ từng thành phần. P6 riêng lẻ giảm điểm. Khoảng cách giữa 126 và cấu hình 94 không có P6 chỉ 0,18 điểm. Mẫu nhỏ và các mốc cùng pha tương quan nên chưa thể khẳng định khác biệt ổn định.

## Rà video và độ phủ

[Bản so sánh](Compare_V1_V2.mp4) có V1 trái, V2 phải. Vòng xanh lá và mũi tên đánh dấu ID. Vòng trắng là bóng quan sát, hồng là nội suy. Cảnh báo vàng “Rà bóng chết” xuất hiện 15 khung từ mốc D mà V2 gán sai, chỉ phục vụ xem lại. Không có bộ phát hiện bóng chết tự động. Tỷ lệ hai đội lũy kế trong từng clip dùng mẫu số thời gian A + B. Độ phủ bằng (A + B) / toàn bộ thời gian kể cả bóng chết.

| Bắt đầu | Clip | Phủ V1 % | Phủ V2 % | Mốc khớp A/B/C V1 → V2 |
|---|---|---:|---:|---:|
| 00:00 | 151 | 71,47 | 83,47 | 20 → 24 |
| 00:30 | 157 | 31,60 | 37,60 | 16 → 19 |
| 01:00 | 163 | 26,27 | 32,93 | 10 → 18 |
| 01:30 | 170 | 42,93 | 38,93 | 15 → 14 |
| 02:00 | 136 | 10,67 | 15,20 | 2 → 3 |
| 02:30 | 139 | 31,33 | 38,80 | 7 → 7 |
| 03:00 | 145 | 6,53 | 21,60 | 2 → 5 |

Độ phủ 1.656 → 2.014 trên 5.250 khung (31,54 → 38,36%, thêm 14,32 giây). Tranh chấp 89 → 300 khung, không cộng vào độ phủ. V2 còn 2.936 khung ngoài A/B/tranh chấp. Rà 00:08,40–00:10,20 đường chuyền, 00:53,40–00:54,00 tranh chấp, 01:18–01:21 nhận bóng, 02:00 trở đi có bóng phụ, 03:28–03:29 thủ môn. Kiểm tra cả thời gian chờ giao bóng đầu clip 151 và chuẩn bị phạt góc cuối 170.

## Căn cứ chấm và giới hạn

Trợ lý đọc ảnh gốc lấy mẫu cách 15 khung game 9, 25 khung game 8, trước khi xem điểm cấu hình. Ảnh trong thư mục theo số clip, mỗi hàng 5 mốc. Tâm bóng từ nhãn vị trí dùng để cắt ảnh khi chỉ có một bóng, chấm màu từ track để nhận biết đội. Khi thiếu hoặc nhiều bóng xem toàn khung. Ảnh có thể thiếu ngữ cảnh giữa các mốc. Đây là nhãn rà nhanh do AI ước lượng, có dùng thông tin phân đội chung với hệ thống, chưa có người xác nhận độc lập. Không đưa nhãn mốc vào thuật toán suy luận. P7 sử dụng bảng thủ môn hiệu chỉnh sẵn cho cả hai game, xem key.jpg và kits trong study.py.

Trong 290 mốc có 44 mốc ? bị loại. Game 9 còn A/B/C/D lần lượt 61/27/30/52, game 8 còn 28/5/5/38. D là bóng chết, gán A/B/C tại D tính dương giả. U là hệ thống chưa rõ, dự đoán U trên A/B/C tính âm giả. C chỉ là ước lượng tranh chấp theo khoảng cách, chưa bao quát phá bóng, bóng bật và không chiến. Trên game 8 V2 nhận đúng 1/5 mốc tranh chấp. Chưa có cơ sở công bố tỷ lệ kiểm soát toàn trận hay độ chính xác theo từng cầu thủ. Nên ưu tiên bóng chết và chọn bóng đang chơi trước khi mở rộng bán kính.

## Tái lập

Từ thư mục gốc chạy bằng Python trong .venv, theo thứ tự outputs/possession3/sample.py và key.py nếu cần xem mẫu, study.py, render.py, verify.py --video. Giữ labels.py cố định. Xem [audit.csv](audit.csv) cho từng mốc, [clips.csv](clips.csv) cho 896 kết quả, [game9.csv](game9.csv) và [game8.csv](game8.csv) cho điểm gộp, CSV theo số clip cho V2. Cơ sở nghiên cứu trong [ghi chú](../possession/research.md).
