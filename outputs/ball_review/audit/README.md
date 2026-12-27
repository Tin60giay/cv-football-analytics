# Kiểm tra SoccerNet và gói V8 trên máy

**Kết luận.** Dùng được để so sánh nội bộ trên cùng dữ liệu, với điều kiện tách bài toán tìm mọi quả bóng khỏi bám bóng đang thi đấu. Đã xác nhận một số nhãn sai trên ảnh gốc. Chưa đủ căn cứ quy phần lớn sai số P2 cho dữ liệu. Không sửa tệp gốc hay thay đổi cấu hình đã chốt.

## Nguồn và cách chia

Đọc 106 clip × 750 khung ở 25 fps trong train.zip và test.zip tại data/SoccerNet/tracking. Các chỉ số khung dưới đây bắt đầu từ 0 như trong gói V8. Cộng 1 để tra gt.txt hay tên ảnh trong ZIP gốc.

|Tập dự án|Game|Clip|Nguồn SoccerNet|Ảnh nguyên khung lấy mẫu|Ảnh có nhãn bóng|Số hộp bóng|
|---|---|---:|---|---:|---:|---:|
|Train|4, 6, 7, 11|67|37 train + 30 test|10.050|9.299|9.401|
|Val|9|20|train|1.000|935|962|
|Test nội bộ|8|19|test|570|535|539|

* Game 7 và 11 thuộc test.zip nhưng được dùng train nội bộ. Không có game trùng giữa ba tập dự án. Không so điểm này trực tiếp với kết quả công bố theo split SoccerNet. Game 8 đã xem, chỉ dùng kiểm tra nội bộ. Với mô hình tải ngoài, cần hỏi tác giả hoặc kiểm tra nguồn train trước khi coi game 9 hay game 8 là trận chưa thấy.
* So SHA-256 của 18.255 JPEG trong soccer_v8.zip gồm 11.620 ảnh lấy mẫu, 4.960 khung bổ sung và 1.675 crop train. Không trùng nguyên tệp giữa các tập. Một cặp giống hệt trong test là 145/0 và 145/1, khung 1 thuộc extra. Không loại trừ ảnh gần giống hoặc dữ liệu tiền huấn luyện trùng.
* Đối chiếu được từng JPEG nguyên khung với ZIP nguồn, 7 CSV với dữ liệu đọc bằng SoccerData, hai bộ nhãn YOLO với hộp đã cắt theo biên và chuẩn hoá, cùng tất cả crop tái tạo bằng seed 42 và crop_labels của dự án. Class bóng là 3 ở main, 0 ở ball. Notebook 18 bản cục bộ lấy JPEG main ghép nhãn ball và chỉ thêm crop vào train. Đây là kiểm tra nhất quán của mã hiện có, không xác nhận từng nhãn gốc đúng hoặc bản trên Drive giống hệt bản máy.
* 75.060 hộp bóng gốc, không có hộp kích thước âm, bằng 0 hoặc vượt biên. Có 5.462 khung không nhãn và 1.022 khung hai nhãn. Hộp val lấy mẫu có trung vị 15 × 14 px ở 1920 × 1080, tương đương 10 × 9,3 px khi thu cạnh dài xuống 1280. Có 315/962 hộp cao dưới 12 px trước khi thu. Sai vài pixel có thể làm IoU giảm mạnh.

## Ảnh kiểm chứng

|Clip|Khung trống nhãn|Chuỗi trống dài nhất|Khung hai nhãn|Bước tâm >60 px|
|---|---:|---:|---:|---:|
|136|13|7|81|4|
|139|41|32|0|8|
|145|77|59|0|6|
|151|0|0|0|9|
|157|4|3|0|25|
|163|56|54|0|2|
|170|150|138|0|0|

Bước tâm chỉ tính hai khung liên tiếp cùng có đúng một nhãn. Bước lớn là tín hiệu cần xem, có thể do bóng hoặc camera chuyển động.

* [spike.jpg](spike.jpg) cho thấy lỗi train 115/105. Hàng trên nhìn quanh vị trí bóng ở khung 104, hàng dưới quanh nhãn ở 105. Hai khung bên cạnh đều khớp bóng nhưng nhãn giữa lại nằm ở giày, cách bóng khoảng 140 px. Đây là trường hợp duy nhất qua bộ lọc hai bước liên tiếp >60 px nhưng tổng dịch chuyển <30 px. Bộ lọc bỏ sót nhiều dạng lỗi khác.
* [random.jpg](random.jpg) lấy 6 khung một nhãn mỗi clip với seed 56. Sau khi xem, kiểm tra thêm các khung lân cận trong [offset.jpg](offset.jpg). Hộp đỏ gốc ở 157/420–421 và 157/670–671 lệch rõ khi bóng đi nhanh. Khung 420 có trong val cách 15 khung. Không có căn cứ dịch đồng loạt toàn video vì các khung bên cạnh lại khớp. Không suy rộng tỷ lệ lỗi từ các ví dụ này.
* [multi.jpg](multi.jpg) cho thấy trong khoảng 136/581–683 có hai quả bóng thật, ID 12 phía sau khung thành và ID 25 phía thủ môn. 81 khung có cả hai. [random.jpg](random.jpg) còn cho thấy 136/506 chỉ có một nhãn nhưng bóng ở sau lưới. Chỉ lọc bỏ khung hai nhãn vẫn chưa đủ để chấm kiểm soát bóng.
* [gaps.jpg](gaps.jpg) lấy giữa 8 đoạn trống từ 5 khung. Trong 7 clip có 341/5.250 khung không nhãn, riêng 170/464–601 dài 5,52 giây. Khoảng trống có thể do ngoài khung hình, che khuất hoặc thiếu nhãn. Chưa xác định từng nguyên nhân. Không tự điền tất cả bằng nội suy.

## Đề xuất trước khi báo cáo

1. Chấm detector trên tất cả hộp theo cùng split, độ phân giải và quy trình. Báo AP50, AP50–95, độ tìm thấy tâm trong ngưỡng định trước và tốc độ. Giữ kết quả gốc, lập bảng riêng cho nhãn đã rà soát, không sửa theo dự đoán của mô hình.
2. Với đường bóng đơn, gán thủ công trạng thái bóng thi đấu nhìn thấy, khuất, ngoài sân hoặc dừng bóng, chưa rõ. Chỉ định đúng quả bóng khi có nhiều ứng viên. Tránh lấy GT đầu tiên. Báo tỷ lệ bám đúng, độ dài mất dấu và số lần bắt nhầm bóng dự phòng. Không tính mọi quả bóng được phát hiện là mục tiêu bắt buộc của tracker một bóng.
3. Tách số đo trực tiếp và nội suy. Thử tắt, lấp tối đa 3 hoặc 5 khung trên game 9, ngắt khi đổi cảnh hoặc dừng trận. Giữ game 8 làm kiểm tra sau khi khóa thông số. Với kiểm soát bóng cần nhãn đội thực sự giữ bóng, báo cả tỷ lệ thời gian chưa rõ. Độ đúng phân đội người không suy ra độ đúng kiểm soát bóng.

## Chạy lại tại project_GPT bằng PowerShell

~~~powershell
.venv/Scripts/python.exe outputs/ball_review/audit/audit.py
.venv/Scripts/python.exe outputs/ball_review/audit/inspect_cases.py
.venv/Scripts/python.exe outputs/ball_review/audit/offset.py
.venv/Scripts/python.exe outputs/ball_review/audit/duplicates.py
~~~

counts.csv tổng hợp theo clip, balls.csv lưu hộp và tâm, images.csv lưu SHA-256 đầy đủ. mad.csv chỉ để xem thay đổi sáng trung bình giữa ảnh giảm 8 lần và khung trước đó, bắt đầu từ khung 1. Dùng images.csv để tra trùng ảnh cả khung 0.
