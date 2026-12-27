# Vòng 6 · Sửa vai trò cầu thủ và trọng tài

**Kết luận.** Khi nhiều cầu thủ bị gán trọng tài trong cùng đoạn video, phân cụm màu áo theo track và bỏ phiếu theo thời gian khôi phục được phần lớn cầu thủ trên 052 và 051. Hai clip thuộc cùng game 3. Chưa chứng minh được mức tăng tương tự trên trận độc lập. Giữ nguyên V8 C+V mặc định vì còn mất thủ môn và tăng lỗi ngược khi chỉ dùng ảnh rời.

[Video 052](roles052.mp4) · [Video 051](roles051.mp4) · [Heatmap 052](heat052.png) · [Heatmap 051](heat051.png) · [Bảng tổng hợp](summary.csv) · [Số liệu chiến thuật](tactics.csv)

## Phương pháp và cách đọc

So sánh trên cùng hộp và ID BoT-SORT + OSNet + GTA-Link. Cấu hình C+V vốn đã gom người khi tracking. Bản thử nghiệm thay vai trò và phân đội sau tracking. Không đổi trọng số hoặc Homography. Chọn consensus trên 033, 052, 091 rồi [khóa mã](locked.txt) trước khi chấm vai trò các clip kiểm tra. Mốc sân của clip mới được tính trước độc lập.

- Chỉ xét sửa khi có ít nhất 4 trọng tài dự đoán trong ít nhất 20% khung. Dùng màu Lab phần thân áo, trung vị theo track. Bỏ kênh sáng, gom hai cụm bằng KMeans có trọng số theo số lượt. Loại các track chủ yếu là thủ môn khỏi phân cụm.
- Nhóm mang nhiều nhãn trọng tài nhất phải chứa ít nhất 65% lượt trọng tài và tương đương ít nhất 2 lượt mỗi khung trong clip. Khôi phục nhãn cầu thủ cho nhóm này và các trọng tài gần màu áo nhóm theo phép chiếu lên trục nối hai tâm màu với ngưỡng 0,30. Chốt theo track khi ít nhất 70% lượt là cầu thủ hoặc tối đa 25% là cầu thủ. Có thể gộp nhầm thủ môn. Đây là các ngưỡng thử nghiệm trên tập phát triển.
- Ghép Hungarian 1–1 theo hộp, IoU ≥ 0,5, chung ba lớp người. P→R là số lượt cầu thủ chuẩn nhận thành trọng tài, R→P là chiều ngược. F1 từng vai trò bằng 2 × số đúng / (số nhãn + số dự đoán). Vòng 5 từng đếm 4.923 lỗi trên hộp detector khớp nhất của riêng đội Left, trước tracking. Con số 4.866 dưới đây tính sau tracking cho cả hai đội và ghép một đối một.
- Chấm lại minimap và chiến thuật bằng quy trình vòng 5, chỉ xét cầu thủ. Tỷ lệ trong 2 m tính trên toàn bộ nhãn hợp lệ kể cả bỏ sót. Heatmap lấy trung bình chồng lấp hai đội. Phép ghép theo vai trò và phép ghép vị trí có mẫu số khác nhau.

## So sánh trên 052

| Cách xử lý | P→R | R→P | F1 cầu thủ | F1 trọng tài |
|---|---:|---:|---:|---:|
| V8 C+V gốc | 4.866 | 148 | 68,43% | 21,09% |
| Vai trò đa số theo track | 5.168 | 53 | 68,0% | 22,0% |
| Ép hai cụm màu thành hai đội | 0 | 874 | 90,2% | 0% |
| Ba cụm màu và OSNet | 2.169 | 214 | 83,4% | 33,2% |
| Chọn nhóm bằng OSNet có điều kiện | 78 | 874 | 89,6% | 0% |
| Chọn nhóm bằng màu có điều kiện | 675 | 150 | 90,0% | 58,3% |
| Thêm ngưỡng màu cho áo trong bóng râm | 181 | 150 | 92,0% | 74,3% |
| Thêm bỏ phiếu theo track | **43** | **94** | **93,08%** | **83,65%** |

[Đủ 12 cấu hình gồm bản gốc](dev.csv). Gộp ba clip phát triển, F1 cầu thủ từ 84,00% lên 93,29%, F1 trọng tài từ 48,21% lên 87,07%. Tỷ lệ trong 2 m từ 68,05% lên 82,81%, heatmap từ 78,98% lên 91,28%. Toàn bộ mức tăng đến từ 052. Lỗi hình học đầu clip 091 vẫn còn.

## Kiểm tra sau khi khóa

| Clip | P→R | R→P | F1 cầu thủ | F1 trọng tài |
|---|---:|---:|---:|---:|
| 051, game 3 | 3.855 → 0 | 24 → 7 | 66,40 → 89,79% | 25,11 → 86,55% |
| 032, game 2 | 0 → 0 | 0 → 0 | 90,5% giữ nguyên | 73,3% giữ nguyên |
| SNMOT-116, game 7 | 0 → 0 | 0 → 0 | 95,8% giữ nguyên | 95,0% giữ nguyên |
| Bảy clip cũ game 8 và 9 | 74 → 74 | 110 → 110 | 94,07% giữ nguyên | 90,98% giữ nguyên |

[Clip kiểm tra](hold.csv) · [Bảy clip cũ](legacy.csv). 051 và 052 bắt đầu ở 08:26 và 17:11 hiệp hai, cùng một trận. 032 cùng trận với 033. Game 7 mới với vòng 5 nhưng SNMOT-116 nằm trong main/images/train của gói V8. Không dùng các số này làm bằng chứng cho trận chưa từng thấy.

| Chỉ số | 052 phát triển | 051 kiểm tra |
|---|---:|---:|
| Định vị trong 2 m | 54,23 → 89,15% | 47,60 → 80,81% |
| Trung vị lỗi trong cặp | 0,73 → 0,75 m | 0,86 → 0,85 m |
| Heatmap trung bình | 54,58 → 91,46% | 46,79 → 82,78% |
| Khung đo đủ hai nhóm / 750 | 0 → 537 | 0 → 379 |
| IoU bao lồi | 0,519 → 0,768 | 0,615 → 0,877 |
| MAE chiều rộng | 9,42 → 2,26 m | 11,32 → 1,69 m |

Mẫu chiến thuật tăng nên cần đối chiếu cả trên mẫu chung. Trên 541 mẫu đội và khung cùng đo được của 052, IoU tăng 0,510 → 0,731. Trên 514 mẫu chung của 051, IoU tăng 0,615 → 0,927. Cải thiện chính đến từ thu hồi người bị thiếu. Số lượt thủ môn đúng giảm 13 → 0 ở 052 và 20 → 0 ở 051. F1 thủ môn gộp có thể tăng do giảm dương giả, nhưng khả năng tìm đúng thủ môn trên hai clip này đã giảm.

## Trận ngoài dự án và đối chứng detector

- Video ngoài SoccerNet 2e57b9_0.mp4 của [Roboflow Sports](https://github.com/roboflow/sports) trong thư mục reproductions. Bản sửa không kích hoạt trong 750 khung. [Rà ảnh cắt](rf_crops.jpg) tại 10 thời điểm cách đều, [bảng từng hộp](rf_sample.csv). AI ước lượng vai trò theo áo, loại 12 hộp khó đọc. Trong 195 lượt xem là cầu thủ có 1 lượt gán trọng tài, 13/13 lượt xem là trọng tài giữ đúng. Cả hai phiên bản như nhau. Không đo được người bỏ sót bằng mẫu này.
- [372 ảnh có nhãn từ 15 nhóm tên nguồn](https://huggingface.co/datasets/martinjolif/football-player-detection) theo CC BY 4.0, gộp các split để kiểm tra ngoài dự án, không huấn luyện. Không coi 15 nhóm là 15 trận độc lập. Không có chuỗi ID liên tục nên chỉ thử nhánh màu theo nhóm nguồn, mỗi hộp một ID. P→R giảm 988 → 917 nhưng R→P tăng 136 → 199. F1 cầu thủ 86,83 → 86,69%, F1 trọng tài 43,02 → 41,21%. Chưa nên dùng cách này cho ảnh rời.
- [So ba detector](detection.csv), 1280 px, conf 0,25, IoU NMS 0,7. Trên 372 ảnh, F1 cầu thủ / trọng tài của V8 là 86,83 / 43,02%, YOLO11m 85,47 / 41,22%, V7 84,00 / 20,31%. Lấy thêm 30 ảnh mỗi clip GSR, trên 052 lần lượt có 205, 208, 185 lỗi P→R. Đổi detector riêng lẻ vẫn còn lỗi ở cả ba.
- [Bảy clip tracking cũ với C+V](old_models.csv), F1 cầu thủ / trọng tài lần lượt là V8 94,07 / 90,98%, YOLO11m 94,77 / 91,89%, V7 92,81 / 86,90%. Đây là F1 vai trò, khác IDF1. Không chọn lại cấu hình theo game 8.

## Tái lập

Xem [mã nguồn](../../experiments/round6). Từ gốc project dùng Python .venv. Cần cache vòng 5 và ablation7. Chạy extra.py và outside.py để lấy dữ liệu, sau đó prepare.py, pitch.py, detectors.py, external_score.py, old_models.py. Dữ liệu trung gian mới lưu chung datasets/bench5 và outputs/bench5 để dùng lại pipeline cũ. Các bước chấm trong experiments/round6 theo thứ tự dưới đây.

```
roles.py dev SNGS-033 SNGS-052 SNGS-091
roles.py legacy M151 M157 M163 M170 M136 M139 M145 RF
tactics.py dev SNGS-052 SNGS-033 SNGS-091
hold.py
preview.py 052
preview.py 051
review_rf.py
verify.py
```

Không sửa checkpoint, không huấn luyện, không thay cấu hình mặc định. Giữ 051 và 032 trong danh sách đã xem khi chạy thí nghiệm tiếp theo.
