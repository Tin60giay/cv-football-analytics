# Vòng 12 · Quỹ đạo khi hai cầu thủ giao nhau

[Video chậm 0,25×](comparison.mp4) · [Điểm hai clip mới](test.csv) · [ID switch](test_switches.csv) · [23 clip cũ](seen.csv) · [Mã nguồn](../../experiments/round12)

**Giữ V8 YOLO26m + C+V mặc định.** Bản thử nghiệm đổi lại đúng hai ID trên một pha của Watford – Wolves. Trên 23 clip cũ tổng số lần đổi ID theo motmetrics không giảm. Chưa có căn cứ để dùng tự động cho thống kê cá nhân.

## Hai clip mới

[Ảnh hai trận](new.jpg) · [Kiểm tra nguồn](sources.csv) · [Đối chiếu nhãn](test_events.csv)

| Clip | Khung | IDF1 C+V | Vòng 11 | Vòng 12 | ID switch 11 → 12 |
|---|---:|---:|---:|---:|---:|
| Leipzig – Bayern, c029 | 725 | 92,12% | 92,12% | 92,12% | 130 → 130 |
| Watford – Wolves, c010 | 892 | 67,46% | 67,48% | 67,64% | 260 → 257 |
| Gộp | 1.617 | 78,19% | 78,21% | 78,30% | 390 → 387 |

24.345 lượt nhãn, 20.837 dự đoán được chấm. Lượt lẫn người 776 → 749, ID dư giữ ở 97. Hai video chưa dùng để phát triển quy tắc. Cả hai thuộc [SportsMOT train](https://huggingface.co/datasets/MCG-NJU/SportsMOT/tree/main), có khả năng đã dùng huấn luyện OSNet. Không trùng mã nguồn với 5 video SportsMOT đã xem và không trùng nguyên JPEG theo 11.725 CRC train V8. Không gọi đây là kiểm tra độc lập với mọi trọng số. Tên test.csv chỉ vai trò trong thí nghiệm nội bộ.

![Watford – Wolves](v_HdiyOtliFiw_c010.jpg)

Khung 867 của Watford – Wolves là lần duy nhất thuật toán can thiệp trên tập mới. Trước khi giao nhau ID 5 và 10 khớp lần lượt nhãn 4 và 12. Sau giao nhau vòng 11 đảo hai nhãn. Vòng 12 khôi phục liên kết theo phiếu hai phía. Điểm quyết định 0,183 chủ yếu đến từ OSNet (0,181). Lợi thế do chuyển động gần 0. Kết quả chưa chứng minh quỹ đạo riêng lẻ đủ để sửa lỗi.

## Các trường hợp đã xem

- [Kiểm tra trên 23 clip](seen_switches.csv) cho 2.911 ID switch ở cả hai bản. IDF1 gộp 77,15% → 77,12%, lượt lẫn người 12.926 → 12.981, ID dư 861 → 865. Ca ID 136 ở c011 giữ nguyên kết quả vòng 11.
- [Bảy lần đổi](seen_events.csv) gồm ba lần đúng theo phiếu hai phía, một lần sai, ba lần chưa rõ. [M170](M170.jpg) giảm 69 → 67 ID switch, [M139](M139.jpg) tăng 41 → 43. Đánh giá cục bộ dùng tối thiểu 4 phiếu và 70% đồng thuận ở mỗi phía trong khoảng 4–18 khung. Đúng ở hai phía vẫn có thể lệch thời điểm hoặc sai về sau.
- [24 điểm nghi vấn TeamTrack](review24.csv) có trung vị dịch chân 1,30 px trong một khung. Chỉ ba điểm có ứng viên cùng ID trong ±10 khung. Có một can thiệp tại khung 185 trước mốc 192 ở đoạn 1710–1740, không điểm nào được tách đúng ngay mốc. IDF1 gộp TeamTrack nhích 69,72% → 69,73%, lượt lẫn người giảm 2.650 → 2.615 nhưng số ID switch vẫn 213. Các điểm nghi vấn dựa vào ghép hộp có thể nhiễu khi che khuất. Hai nhóm F ghi năm 2020 và 2022 có vị trí cầu thủ nối tiếp tại giây 900, nên không lấy làm hai trận riêng.

## Cách làm

Thử [11 cấu hình](dev.csv) trên 20 clip đã xem, loại game 8 khỏi chọn phương pháp. Chọn multi10 theo IDF1 trung bình 77,32% so với 77,26% ở vòng 11. [Khóa mã](locked.json) trước khi chấm hai clip mới. Dùng hai quỹ đạo có hộp gần nhau, bù chuyển động camera, chuẩn hóa tọa độ chân theo chiều cao người. So chi phí giữ và đổi liên kết theo vị trí ngoại suy cùng chênh lệch vận tốc, ước lượng thêm gia tốc từ hai nửa cửa sổ. Bản chọn kết hợp cửa sổ 4–18 và 8–30 khung với OSNet và màu Lab nếu có. Tọa độ sân NBJW chỉ tham gia các đối chứng khi đủ dữ liệu. Quy tắc đổi hai ID từ thời điểm gần nhất đến cuối clip, không thêm hộp, không đổi đội. Hạn chế chính là cần cả hai chuỗi tồn tại đủ dài ở hai phía, và đổi đến cuối clip có thể lan lỗi sang đoạn khác.

IDF1 gộp theo tổng lượt đúng danh tính. So IoU ≥ 0,5, loại dự đoán trọng tài như vòng 11. ID switch lấy từ motmetrics, khác cột changes ghép từng khung. Lượt lẫn người là số cặp ghép khác nhãn phổ biến nhất trong mỗi ID. Đã đối chiếu IDF1 với motmetrics, kiểm tra không trùng ID mỗi khung và giữ nguyên hộp trên 25 clip. Hai kiểm thử tổng hợp giao nhau đúng và đảo ID đều đạt.

## Chạy lại

Dùng Python .venv tại gốc project với cache cũ. Các tệp dưới đây thuộc experiments/round12. Có thể bỏ ba lệnh đầu nếu đã có cache mới.

~~~text
fetch.py index
fetch.py v_1yHWGw8DH4A_c029 v_HdiyOtliFiw_c010
prepare12.py v_1yHWGw8DH4A_c029 v_HdiyOtliFiw_c010
study12.py dev
study12.py seen
study12.py test
audit12.py
audit12.py test
checks.py
preview12.py
~~~

Dùng apply12.py tracks11.csv feature.npy gmc.npy new.csv với track vòng 11, 518 đặc trưng theo thứ tự dòng và GMC gốc. Các tệp *_final.csv giữ r11_id cùng track_id sau sửa. Các tệp *_actions.csv liệt kê khung và cặp được đổi. Bước tiếp theo nên thử gán lại cục bộ quanh che khuất, cho phép một hộp biến mất và giới hạn sửa đến lần đứt track kế tiếp.
