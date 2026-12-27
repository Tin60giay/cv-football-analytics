# Đường bóng trên video

Mở [trình xem](index.html) tại chỗ, giữ Source.mp4, player.js và tracks.js trong cùng thư mục. Chọn mã clip để nhảy tới pha tiêu biểu. Tắt Bám bóng để đối chiếu. Dùng [bản 42 giây](Highlights.mp4) hoặc [bản 3 phút 30 giây](Ball_Trail.mp4) khi chiếu toàn màn hình.

Dữ liệu gồm 7 clip SNMOT 151, 157, 163, 170, 136, 139 và 145 đã dùng trước đó. Mỗi clip dài 750 khung ở 25 fps. Dự đoán KI offline từ outputs/round2 được đối chiếu theo từng khung với outputs/possession_v3. Trong 5.250 khung có 4.629 vị trí không nội suy, 240 vị trí nội suy và 381 khung trống. Trong các khung có vị trí, 438 khung có cờ nhiều ứng viên. Cờ này cảnh báo nguy cơ bám bóng phụ.

Các điểm cũ được biến đổi sang góc nhìn hiện tại bằng ma trận affine từ outputs/ablation7. Vệt giữ 22 vị trí, rút còn 5 khi có nhiều ứng viên. Vệt đặt lại khi đổi clip, mất dấu, đổi trạng thái nhiều ứng viên hoặc bước nhảy vượt 105 px trên ảnh 1920 × 1080 sau bù camera. Đây là tham số hiển thị. Quỹ đạo 2D có thể lệch khi bám nhầm hoặc camera chuyển động mạnh. Không suy ra tốc độ km/h hay vị trí 3D.

Từ thư mục gốc chạy `.venv/scripts/python experiments/ball_trail/trail.py` để dựng lại ba MP4 và tracks.js từ dữ liệu đã lưu. Lệnh ghi đè các tệp trên. Thêm đối số preview để chỉ xuất bốn ảnh mẫu.
