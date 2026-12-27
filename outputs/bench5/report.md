# Vòng 5 · Minimap, bản đồ nhiệt và đội hình chính xác đến đâu?

**Dùng được để minh họa vị trí và vùng hoạt động trong clip, cần cảnh báo khi thiếu người hoặc lệch sân.** Trên ba clip validation GSR, 20.037/29.444 lượt cầu thủ trong sân có dự đoán ghép được và sai số tối đa 2 m (68,05%). Trong riêng 22.550 cặp ghép có tọa độ, tỷ lệ đó là 88,86%. Cần nêu rõ mẫu số khi báo cáo.

[Quy trình và nguồn dữ liệu](../../experiments/bench5/README.md) · [Tổng hợp](summary.csv) · [Đối chiếu từng vị trí](matches.csv) · [Hình so sánh heatmap](heat.png) · [Kiểm tra đường sân](review.jpg)

## 1. Minimap trên SoccerNet GSR 2024

Ba clip 033, 052, 091 thuộc game 2, 3, 5. Chọn ba clip đầu theo thứ tự lưu trong gói valid, tổng 90 giây. Giữ V8 C+V và NBJW của vòng 4. Không tìm thấy CRC JPEG trùng với gói soccer_v8.zip hoặc train.zip, test.zip tracking local. Phép kiểm tra này không loại trừ ảnh mã hóa lại hay dữ liệu từng được dùng để huấn luyện mô hình bên ngoài. Kết quả là kiểm tra nội bộ trên tập con, không phải điểm GS-HOTA hoặc bảng xếp hạng SoccerNet.

Có 29.589 lượt cầu thủ theo khung, 9 thiếu tọa độ và 136 ngoài sân. Dự đoán có 24.163 điểm cầu thủ, trong đó 22.550 khớp nhãn hợp lệ qua hộp ảnh IoU ≥ 0,5. Ghép một đối một, chưa yêu cầu đúng đội hay ID. Tỷ lệ ghép trên điểm dự đoán là 93,32%. Trên toàn bộ nhãn hợp lệ là 76,59%. Có phép chiếu 2.232/2.250 khung (99,20%), gồm 449 mốc giữ lại và 1.783 khung nội suy. Đây là tập khác với 7 clip vòng 4.

| Clip | Cặp / nhãn | Trung vị m | Trung bình m | P90 m | ≤ 2 m trong cặp | ≤ 2 m trên mọi nhãn |
|---|---:|---:|---:|---:|---:|---:|
| 033 | 5.214 / 6.187 | 0,62 | 0,80 | 1,56 | 94,04% | 79,25% |
| 052 | 6.926 / 12.445 | 0,73 | 0,83 | 1,40 | 97,44% | 54,23% |
| 091 | 10.410 / 10.812 | 0,81 | 1,56 | 4,98 | 80,55% | 77,55% |
| Gộp | 22.550 / 29.444 | 0,74 | 1,16 | 2,21 | 88,86% | 68,05% |

RMSE 1,81 m. Trong bán kính 1 m có 15.325 cặp, đạt 67,96% trong cặp và 52,05% mọi nhãn. P90 nghĩa là 90% cặp có sai số không vượt mức đó. Cột both của summary.csv đếm mẫu đội và khung đo được, không phải số khung đủ hai đội.

**Lỗi hình học.** Trên cùng 22.550 cặp, thay điểm chân V8 bằng điểm chân hộp chuẩn, trung vị sai số còn 0,70 m và P90 2,15 m. Khoảng dịch trung vị do thay hộp là 0,13 m. Riêng 091, trung vị lỗi 6 giây đầu là 5,21 m so với 0,71 m phần còn lại. [Xem vòng tròn giữa sân lệch ở 4,28 giây](review.jpg). Có phép chiếu vẫn có thể sai. Nhãn vị trí GSR là tham chiếu của bộ dữ liệu, chưa có phép đo GPS độc lập.

## 2. Hiệu chỉnh từng ảnh trên SoccerNet Calibration 2023

100 ảnh lấy cách đều trong valid, 63 ảnh vượt bước kiểm tra hình học tĩnh. Trên 1.930 điểm vạch có kết quả, khoảng cách trung vị tới đúng vạch chiếu là 2,11 px và P90 là 6,61 px ở 960 × 540. Có 1.646 điểm trong 5 px, tương ứng 85,28% trên điểm có kết quả và 62,59% trên tất cả 2.630 điểm nhãn hợp lệ. [Dữ liệu từng điểm](cal_points.csv).

Ảnh rời không có cơ chế bù camera và nối mốc của video. Hai tập có góc máy khác nhau. Không dùng chênh lệch 63% với 99,20% để kết luận mức cải thiện nhờ nội suy.

## 3. Bản đồ nhiệt theo đội

Độ chồng lấp trung bình của 6 cặp đội và clip là **78,98%** sau làm mượt, Pearson 0,839 và JSD 0,110. Lưới 21 × 14 không làm mượt đạt 71,58%. Bản đồ chuẩn và dự đoán đều chuẩn hóa tổng về 1. Điểm cao không đảm bảo đếm đủ người. Con số 98,28% vòng 4 đo sự ổn định giữa hai cách lấy mẫu, không dùng thay kết quả này.

| Clip | Left | Right | Left dùng hộp và đội chuẩn | Right dùng hộp và đội chuẩn |
|---|---:|---:|---:|---:|
| 033 | 91,77% | 92,82% | 93,95% | 94,41% |
| 052 | 27,90% | 81,26% | 93,50% | 95,36% |
| 091 | 91,07% | 89,08% | 91,63% | 89,58% |

[Heatmap thực tế](heat.csv) · [Đối chứng hộp và đội chuẩn](oracle_heat.csv) · [Kiểm tra phân lớp 052](diagnosis052.csv)

**Lỗi đầu vào ở 052.** Với mỗi hộp chuẩn, xét hộp detector trùng nhất đạt IoU ≥ 0,5, không ép ghép một đối một trong phép chẩn đoán riêng này. Trong 5.612 lượt đội Left, 4.923 bị gán trọng tài, 117 thủ môn, 424 cầu thủ và 148 không khớp. Sai phân lớp xuất hiện trước tracking. Đội này không có khung đủ 4 người để đo hình dạng. Đối chứng thay cả hộp và đội chuẩn trên ba clip, giữ nguyên hiệu chỉnh sân, tăng trung bình chồng lấp lên 93,07%. Đây là phép cô lập lỗi, không phải điểm đạt được khi chạy tự động.

## 4. Cấu trúc nhóm nhìn thấy

Có 3.740 mẫu đội và khung đủ 4–10 người theo GSR, đo được 2.864 mẫu (76,58%). Mỗi lỗi dưới đây tính trên mẫu có kết quả. Thiếu người ở biên dễ làm thay đổi mạnh chiều rộng, chiều sâu và diện tích.

| Clip | Mẫu đo / đủ chuẩn | Lỗi tâm m | MAE rộng m | MAE sâu m | MAE diện tích m² | IoU bao lồi |
|---|---:|---:|---:|---:|---:|---:|
| 033 | 637 / 740 | 1,40 | 1,53 | 1,29 | 40,31 | 0,797 |
| 052 | 732 / 1.500 | 3,75 | 9,42 | 7,97 | 130,03 | 0,519 |
| 091 | 1.495 / 1.500 | 1,83 | 1,82 | 1,01 | 33,34 | 0,724 |
| Gộp | 2.864 / 3.740 | 2,22 | 3,70 | 2,85 | 59,60 | 0,688 |

Sai số tuyệt đối trung bình khoảng cách hai tâm là 0,48 m trên 959 khung có đủ hai nhóm, gồm 214 khung 033 và 745 khung 091. Không có khung 052. Sai lệch chung có thể triệt tiêu khi lấy khoảng cách. Khi số người dự đoán bằng số người chuẩn, MAE chiều rộng là 1,73 m, khi khác số người là 7,82 m. Bằng số người vẫn có thể nhầm danh tính. [Chi tiết từng đội](shape.csv).

**Ưu tiên cải thiện** là sửa nhầm cầu thủ với trọng tài trên trận mới và kiểm tra vạch sân ở xa cụm mốc. Đánh giá lại trên trận chưa dùng để sửa lỗi. Không suy ra đội hình toàn trận, tốc độ hay quãng đường cá nhân từ các điểm trên.

