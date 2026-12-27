# Ball Possession V3 · Bóng chết, bóng phụ và thủ môn tự động

[Xem từng pha](index.html) · [Video 3 phút 30 giây](Compare_V2_V3.mp4) · [Điểm](scores.csv) · [Đoạn cảnh báo](events.csv) · [Dòng thời gian](timeline.csv) · [Mã](../../experiments/possession_v3)

**Kết quả chính.** Trên 90 mốc bóng chết đã rà, số lần gán nhầm A/B/tranh chấp giảm từ 29 xuống 4. Trên 156 mốc còn bóng trong cuộc, số lần đúng tăng 90 → 96. Độ phủ A/B trên mọi khung giảm từ 2.014 xuống 1.732 trên 5.250 khung (38,36% → 32,99%). V3 vẫn là thử nghiệm offline. Giữ cấu hình mặc định người và bóng.

| Mẫu rà | Macro-F1 V2 → V3 | Gán A/B/C ở mốc bóng chết | Đúng A/B/C khi bóng sống | Chưa rõ khi bóng sống |
|---|---:|---:|---:|---:|
| Game 9, chọn cấu hình | 61,08 → 65,89% | 22 → 0 trên 52 | 75 → 75 trên 118 | 35 → 35 |
| Game 8, kiểm tra nội bộ | 42,37 → 50,35% | 7 → 4 trên 38 | 15 → 21 trên 38 | 19 → 13 |

[Ai gán gì ở từng mốc](audit.csv) · [Từng clip](clips.csv) · [So sánh cấu hình game 9](dev.csv) · [Khóa mã](locked.json)

Giữ 290 mốc rà vòng 3, bỏ 44 mốc không chắc. Đây là nhãn AI ước lượng từ ảnh và màu đội, chưa có người xác nhận độc lập. Hai trận đã xem. Điểm được tính trên từng game như vòng 3, trung bình đều F1 A/B/tranh chấp. Mốc D gán A/B/C bị tính dương giả. Từ chối tại D không nhất thiết là phát hiện được bóng chết. V3 đánh dấu restart hoặc boundary tại 66/90 mốc D và 1/156 mốc bóng sống. Những mốc D còn lại gồm 1 cảnh báo nhiều bóng, 19 chưa rõ vì nguyên nhân khác và 4 gán sai. Không tính A/B gộp giữa các clip thành thời gian kiểm soát của một CLB.

## Thành phần

- Giữ KI của V8 + Boxer, hộp và ID người V8 C+V. Đọc vai trò và đội từ *_segments.csv vòng 7, bỏ bảng ID thủ môn thủ công khi suy luận V3. Giữ logic chạm, tranh chấp, chuyền và Viterbi của V2. Không train lại. Không đưa các bản sửa ID thử nghiệm 9–12 vào V3.
- Ước lượng tâm bóng trên mặt sân chuẩn 105 × 68 m từ homography NBJW. Tốc độ ảnh tính sau bù camera. Chặn bóng gần như đứng yên ít nhất 28 khung ở đầu clip hoặc gần điểm giao bóng, cầu môn hay đường biên. Chặn khi hình chiếu ra ngoài kéo dài với tốc độ thấp, chờ tín hiệu bóng vào lại, tối đa 75 khung bổ sung. Ước lượng có thể sai với bóng bổng hoặc khi hình học lệch. Không có tiếng còi hay xác nhận từ trọng tài.
- Kiểm tra thêm ứng viên cách tâm KI ít nhất 70 px, đủ tin cậy hoặc được hai model cùng phát hiện, có hỗ trợ qua nhiều khung. Khi nghi ngờ, để chưa rõ. Không tự thay bóng bằng một ứng viên khác. Cờ multi giữ cả trường hợp trùng với cảnh báo bóng chết. Ba trạng thái loại khỏi gán đội theo ưu tiên restart, boundary, multiple lần lượt chiếm 723, 609, 76 khung. Những cảnh báo này chặn nối đường chuyền qua đoạn không chắc.
- Thử 18 tổ hợp tự động trên game 9. Trong nhóm dùng cả ba thành phần chọn mask 15 theo macro-F1 rồi lỗi D và nhầm đội. Mask 7 bỏ kiểm tra nhiều bóng đồng điểm trên cả hai game và phủ thêm 15 khung. Chưa thấy lợi ích riêng của bộ lọc bóng phụ trên các mốc rà. Mask 0 chỉ đổi vai trò và đội, mask -1 là V2 gốc. Không so số mask trực tiếp với vòng 3.

## Các pha nên xem

| Clip | Thời gian trong clip | Quan sát |
|---|---|---|
| 151 | 0–6,04 s | V2 gán A ngay khi chờ giao bóng. V3 tạm dừng. |
| 170 | 27 s | V3 ngừng gán đội khi chờ phạt góc. |
| 136 | 20 s | Có nhiều ứng viên, đồng thời bóng KI gần như đứng yên. Xem cờ multi trong CSV. |
| 139 | 26–29 s | Bốn mốc D còn sai ở khung 650, 675, 700, 725. Cần nhận ra khoảng dừng khi bóng vẫn di chuyển trong sân. |
| 145 | 17–22 s | Sáu mốc được khôi phục. V2 xem ID 192 là cầu thủ chưa rõ đội, V3 nhận thủ môn A và nối pha chuyền về. |

## Tái lập

Chạy các tệp trong experiments/possession_v3 từ gốc project bằng Python .venv, dùng cache vòng 2, 4, 7 và full19. Giữ nguyên outputs/possession3/audit.csv. Trình dựng chỉ dùng bảng thủ môn cũ để vẽ nửa V2. Các tệp CSV theo số clip là đầu ra V3. Giữ video cùng thư mục với index.html.

~~~text
evaluate.py dev
evaluate.py
render.py
review.py
verify.py --video
~~~

Kiểm tra logic nút nhảy và dòng thời gian bằng node experiments/possession_v3/check_page.cjs. Mô phỏng sự kiện bằng Node, chưa thử phát trong từng trình duyệt.
