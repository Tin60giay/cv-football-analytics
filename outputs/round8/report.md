# Vòng 8 · Camera và hướng phòng ngự

Giữ V8 YOLO26m + C+V và NBJW hiện tại. Bản camera thử nghiệm giúp thêm 150 lượt cầu thủ trong bán kính 2 m trên 60.054 nhãn, chủ yếu ở 033. Đầu 091 vẫn khó. M116 có dấu hiệu bất nhất nhãn đội. Giữ nguyên toàn bộ nhãn và điểm vòng 7.

## Định vị cầu thủ

[Điểm camera](scores.csv) · [Đối chứng chỉ thêm đường sân](lines/scores.csv) · [Từng lượt](errors.csv.gz)

Dùng 4.500 khung của 6 clip GSR đã xem, thuộc 3 trận. Dùng lại hộp cầu thủ từ bench5, ghép Hungarian IoU ≥ 0,5 với nhãn trên sân. Lọc tọa độ ngoài sân và chân chạm đáy ảnh như vòng 5. Trung vị và P90 tính trên cặp có tọa độ. Tỷ lệ trong 2 m chia cho mọi nhãn trong sân, gồm cả lượt bỏ sót. Baseline trên 033/052/091 khớp vòng 5 với 22.550 cặp và 20.037/29.444 nhãn trong 2 m.

| Mẫu | Trung vị gốc → camera (m) | P90 gốc → camera (m) | Số lượt trong 2 m gốc → camera |
|---|---:|---:|---:|
| 032 | 0,862 → 0,862 | 2,07 → 2,06 | 6.772 → 6.773 |
| 033 | 0,617 → 0,584 | 1,56 → 1,37 | 4.903 → 5.020 |
| 051 | 0,861 → 0,858 | 3,07 → 3,07 | 4.988 → 4.986 |
| 052 | 0,734 → 0,722 | 1,40 → 1,37 | 6.749 → 6.752 |
| 053 | 0,723 → 0,676 | 1,69 → 1,62 | 5.660 → 5.691 |
| 091 | 0,812 → 0,805 | 4,98 → 4,88 | 8.385 → 8.385 |
| Gộp | 0,779 → 0,766 | 2,08 → 2,04 | 37.457 → 37.607 |
| Riêng 150 khung đầu 091 | 5,212 → 5,126 | 7,10 → 7,02 | 229 → 229 |

Trên 41.908 cặp có tọa độ ở cả hai bản, sai số trung bình giảm 1,110 → 1,089 m. Bản camera thêm 17 cặp ở 053. Tỷ lệ trong 2 m gốc / thêm đường sân / camera là 62,37% / 62,48% / 62,62%. Riêng bộ ba vòng 5 đạt 68,05% / 68,39% / 68,46%. Các khung liên tiếp phụ thuộc nhau. Chưa kiểm định trên trận độc lập.

Hai bản dùng điểm và đoạn thẳng NBJW dài từ 40 px trên ảnh 960 × 540. Tối ưu sai số chiếu điểm và khoảng cách từ đầu đoạn đến đường tương ứng bằng soft L1. Bản đường sân ước lượng trực tiếp homography. Bản camera tự triển khai tối ưu 7 tham số gồm tâm camera, ba góc và tiêu cự, giả định camera gần giữa sân, chỉ thử khi các điểm trải dọc sân tối đa 30 m. Đây là thử nghiệm riêng, chưa chạy PnLCalib chính thức. Lấy trung vị dịch chuyển lưới trong ±12 khung khi có ít nhất 3 mẫu nhất quán, giữ phép chiếu cũ khi thiếu căn cứ. Không dùng nhãn để tạo phép chiếu.

## Kiểm tra chéo 091

![Vòng tròn giữa sân ở khung 107](circle.jpg)

Điểm vàng là nhãn đường sân. Đường tím là vòng tròn chiếu từ sân chuẩn. Từ trái qua phải là bản gốc, camera và phép chiếu chỉ dùng để kiểm tra nhãn chân cầu thủ. Ở [khung 107](frame107.jpg), bản camera giữ phép chiếu cũ. Vòng tròn suy từ chân cầu thủ nằm ngoài phần ảnh hiển thị.

Với từng khung, lấy trung vị khoảng cách từ điểm nhãn vòng tròn đến mẫu gần nhất trên đường tròn chiếu lên ảnh. [Trung vị qua 150 khung](circle.csv) là 9,49 px ở bản gốc và 9,05 px ở bản camera. Khi khớp homography từ tọa độ mét và chân hộp chuẩn của cầu thủ, sai lệch vòng tròn lên tới 65,48 px ở trung vị dù sai số khớp chân trung vị từng khung dưới 2 px. Các cầu thủ tập trung một vùng nên ngoại suy có thể thiếu ổn định. Chưa đủ cơ sở quy toàn bộ sai số 5 m cho camera hoặc kết luận nhãn sai. Nên kiểm tra thêm mốc sân trải rộng trước khi tối ưu tiếp theo nhãn mét.

## Hướng phòng ngự

![M116 ngay trước cú đá](corner.jpg)

[Kiểm tra trên 16 clip](direction.csv) · [Các đoạn gần góc](corners.csv) · [Đối chiếu màu áo](kits.jpg)

Dùng tọa độ vòng 7 để kiểm tra riêng. Tìm cầu thủ cách góc sân tối đa 3,5 m khi có ít nhất 8 cầu thủ đã gán đội trong vùng 18 m trước cầu môn, ngang sân từ 14 đến 54 m. Cần 10 lượt cùng ID và đội, cách nhau tối đa 3 khung. Giả thuyết đội đối diện người đứng gần góc là đội phòng ngự. Nếu có hai đội cùng cho tín hiệu thì để ngỏ. Đây là phép kiểm tra phụ, chưa xác nhận bóng hoặc động tác đá tự động.

- M067, M103, M116, M145 đồng thuận với đội thủ môn phổ biến gần cầu môn vòng 7. M170 có cả hai đội gần góc. 11 clip còn lại không đủ tín hiệu. Không dùng tỷ lệ đồng thuận làm độ chính xác.
- M116 có ID 7 thuộc nhóm 0 gần góc phải trong 93 khung từ 106 đến 198. Khung 154 cho thấy áo trắng quần xanh thực hiện phạt góc, đội đỏ phòng ngự. Vòng 7 gán thủ môn nhóm 1, tức đỏ. Nhãn track 19 ghi left, cùng nhóm nhãn với áo trắng. Bảng ảnh màu áo xếp theo từng cặp cột cầu thủ left, cầu thủ right, thủ môn left, thủ môn right ở M116–119. Mã left/right thay đổi giữa clip, cần đối chiếu màu áo trong từng clip.
- Giữ điểm chính thức nội bộ theo nhãn M116 là 0/552 đúng đội trong số nhận đúng vai trò. Không đảo đội hay sửa nhãn. Nên rà thủ công trường hợp này trước khi dùng để chọn thuật toán.

## Tái lập từ thư mục project

Dùng Python .venv và cache các vòng trước. Mã ở [experiments/round8](../../experiments/round8). Chạy theo thứ tự sau.

~~~powershell
.venv/scripts/python experiments/round8/lines.py 091 033 052 032 051 053
.venv/scripts/python experiments/round8/score.py --lines
.venv/scripts/python experiments/round8/refine.py 091 033 052 032 051 053
.venv/scripts/python experiments/round8/score.py
.venv/scripts/python experiments/round8/audit.py
~~~
