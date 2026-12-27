# Ablation Study · Theo dõi cầu thủ trên SoccerNet

Báo cáo nội bộ CV Football. Ba detector dùng cùng 7 clip, 750 khung hình mỗi clip, 25 hình/giây. Có 5.250 khung hình nguồn, 15.750 lượt suy luận detector và 504 kết quả theo clip. 24 cấu hình xử lý dùng chung các dự đoán của từng detector. P2 và quỹ đạo bóng nằm ngoài thí nghiệm này.

## Lựa chọn trên game 9 và kiểm tra trên game 8

Chọn một cấu hình cho mỗi detector bằng IDF1 trung bình của 4 clip game 9. Nếu bằng điểm, xét độ đúng đội, số lần đổi ID, MOTA rồi số bước. Chỉ đối chiếu trên 3 clip game 8 sau khi khóa lựa chọn. Mỗi game có ít clip và đã được dùng trong phát triển. Kết quả không phải điểm thi SoccerNet hay bằng chứng tổng quát cho trận mới.

| Detector | Chọn | IDF1 G9 | IDF1 G8 | Δ G8 so A (điểm %) | MOTA G8 | Đổi ID G8 | Đúng đội G8 | Có đội G8 |
|---|---|---|---|---|---|---|---|---|
| V7 · YOLO11s | C+V | 75,70% | 73,75% | +10,57 | 80,96% | 238 | 97,49% | 99,12% |
| V8 · YOLO26m | C+V | 81,37% | 77,86% | +9,04 | 85,99% | 144 | 94,99% | 99,50% |
| YOLO11m | C+V | 78,23% | 80,87% | +11,14 | 87,22% | 145 | 92,93% | 99,16% |

![Đối chiếu IDF1](comparison.png)

## Giải thích mã cấu hình

- **A** dùng BoT-SORT.
- **B** dùng BoT-SORT + OSNet.
- **C** dùng BoT-SORT + OSNet + GTA-Link.
- **D** dùng Deep-EIoU.
- **E** dùng Deep-EIoU + OSNet.
- **F** dùng Deep-EIoU + OSNet + GTA-Link.

Mỗi nhánh thử bốn tổ hợp. Không có hậu tố là gán đội theo màu áo với lịch sử ngắn. **+V** thêm tổng hợp màu áo theo track và bỏ phiếu offline. **+P** thêm bộ lọc màu cỏ HSV và đa giác bao mặt sân, đánh giá chân người theo đa số trong tối đa 5 quan sát gần nhau cùng ID. Hai bước có thể kết hợp. F+V+P tương ứng nhánh người của video FULL. ID chỉ nhất quán trong cùng clip và cùng phương án.

## Chi tiết mốc A, video FULL và cấu hình chọn

| Game | Detector | Phương án | IDF1 | MOTA | Đổi ID | Đứt đoạn | FP | FN | Đúng đội | Có đội |
|---|---|---|---|---|---|---|---|---|---|---|
| 9 | V7 · YOLO11s | A | 60,97% | 89,21% | 196 | 517 | 1562 | 2317 | 94,95% | 95,97% |
| 9 | V7 · YOLO11s | F+V+P | 72,41% | 86,39% | 455 | 596 | 2646 | 2080 | 97,98% | 99,79% |
| 9 | V7 · YOLO11s | C+V | 75,70% | 88,93% | 184 | 538 | 1831 | 2167 | 96,37% | 99,88% |
| 9 | V8 · YOLO26m | A | 64,78% | 91,28% | 135 | 325 | 812 | 2289 | 94,93% | 96,12% |
| 9 | V8 · YOLO26m | F+V+P | 73,39% | 88,89% | 484 | 381 | 1850 | 1825 | 95,49% | 99,60% |
| 9 | V8 · YOLO26m | C+V | 81,37% | 91,12% | 174 | 355 | 1067 | 2064 | 99,56% | 99,84% |
| 9 | YOLO11m | A | 65,17% | 91,40% | 119 | 395 | 862 | 2228 | 95,56% | 96,46% |
| 9 | YOLO11m | F+V+P | 74,77% | 89,91% | 353 | 445 | 1626 | 1816 | 97,53% | 99,64% |
| 9 | YOLO11m | C+V | 78,23% | 91,63% | 130 | 418 | 1108 | 1909 | 97,23% | 99,73% |
| 8 | V7 · YOLO11s | A | 63,19% | 81,63% | 247 | 515 | 1415 | 2924 | 88,47% | 89,84% |
| 8 | V7 · YOLO11s | F+V+P | 57,97% | 75,78% | 723 | 641 | 2756 | 2577 | 91,00% | 98,89% |
| 8 | V7 · YOLO11s | C+V | 73,75% | 80,96% | 238 | 529 | 1719 | 2802 | 97,49% | 99,12% |
| 8 | V8 · YOLO26m | A | 68,81% | 86,29% | 146 | 367 | 810 | 2468 | 89,75% | 91,68% |
| 8 | V8 · YOLO26m | F+V+P | 64,81% | 83,26% | 489 | 424 | 1559 | 2129 | 90,95% | 99,75% |
| 8 | V8 · YOLO26m | C+V | 77,86% | 85,99% | 144 | 371 | 992 | 2360 | 94,99% | 99,50% |
| 8 | YOLO11m | A | 69,73% | 87,11% | 117 | 340 | 844 | 2266 | 89,51% | 91,39% |
| 8 | YOLO11m | F+V+P | 70,89% | 84,83% | 390 | 389 | 1466 | 1940 | 89,42% | 99,48% |
| 8 | YOLO11m | C+V | 80,87% | 87,22% | 145 | 354 | 970 | 2089 | 92,93% | 99,16% |

## Tác động khi chỉ đổi một bước

Số dương ở cột IDF1 hoặc độ đúng đội là tăng theo điểm phần trăm. Số âm ở cột đổi ID là bớt lỗi. Cột thắng đếm số clip IDF1 tăng so với trước. +V chỉ đổi nhãn đội, không tác động ID. D → E bao gồm cả khôi phục sau che khuất dựa vào ngoại hình.

| Game | Detector | Trước → sau | Δ IDF1 | Thắng | Δ đổi ID | Δ đúng đội | Δ MOTA |
|---|---|---|---|---|---|---|---|
| 9 | V7 · YOLO11s | A → B | +3,48 | 4/4 | 0 | +0,52 | -0,31 |
| 9 | V7 · YOLO11s | B → C | +11,26 | 4/4 | -12 | +0,00 | +0,03 |
| 9 | V7 · YOLO11s | D → E | +10,71 | 4/4 | -141 | +3,45 | +0,44 |
| 9 | V7 · YOLO11s | E → F | +5,98 | 4/4 | 13 | +0,00 | -0,03 |
| 9 | V7 · YOLO11s | C → C+V | +0,00 | 0/4 | 0 | +0,91 | +0,00 |
| 9 | V7 · YOLO11s | C → C+P | -0,02 | 0/4 | -1 | -0,00 | -0,24 |
| 9 | V8 · YOLO26m | A → B | +1,72 | 3/4 | 60 | +0,15 | -0,22 |
| 9 | V8 · YOLO26m | B → C | +14,87 | 4/4 | -21 | +0,00 | +0,06 |
| 9 | V8 · YOLO26m | D → E | +8,64 | 4/4 | -143 | +3,74 | +0,92 |
| 9 | V8 · YOLO26m | E → F | +7,54 | 4/4 | -11 | +0,00 | +0,03 |
| 9 | V8 · YOLO26m | C → C+V | +0,00 | 0/4 | 0 | +4,48 | +0,00 |
| 9 | V8 · YOLO26m | C → C+P | -0,16 | 0/4 | 0 | -0,00 | -0,27 |
| 9 | YOLO11m | A → B | +3,06 | 3/4 | 44 | +0,07 | +0,14 |
| 9 | YOLO11m | B → C | +10,01 | 4/4 | -33 | +0,00 | +0,09 |
| 9 | YOLO11m | D → E | +11,32 | 4/4 | -128 | +2,15 | +0,28 |
| 9 | YOLO11m | E → F | +6,03 | 4/4 | -11 | +0,00 | +0,03 |
| 9 | YOLO11m | C → C+V | +0,00 | 0/4 | 0 | +1,60 | +0,00 |
| 9 | YOLO11m | C → C+P | -0,16 | 0/4 | 0 | +0,00 | -0,26 |
| 8 | V7 · YOLO11s | A → B | +4,95 | 3/3 | 4 | +2,47 | -0,72 |
| 8 | V7 · YOLO11s | B → C | +5,61 | 3/3 | -13 | +0,00 | +0,06 |
| 8 | V7 · YOLO11s | D → E | +7,47 | 3/3 | -15 | +4,91 | +0,18 |
| 8 | V7 · YOLO11s | E → F | +2,77 | 3/3 | 15 | +0,00 | -0,04 |
| 8 | V7 · YOLO11s | C → C+V | +0,00 | 0/3 | 0 | +6,55 | +0,00 |
| 8 | V7 · YOLO11s | C → C+P | +0,00 | 0/3 | 0 | +0,00 | +0,00 |
| 8 | V8 · YOLO26m | A → B | +3,53 | 3/3 | 9 | +1,42 | -0,35 |
| 8 | V8 · YOLO26m | B → C | +5,52 | 3/3 | -11 | +0,00 | +0,04 |
| 8 | V8 · YOLO26m | D → E | +5,54 | 2/3 | -59 | +4,92 | +0,43 |
| 8 | V8 · YOLO26m | E → F | +2,13 | 2/3 | 5 | +0,00 | -0,02 |
| 8 | V8 · YOLO26m | C → C+V | +0,00 | 0/3 | 0 | +3,82 | +0,00 |
| 8 | V8 · YOLO26m | C → C+P | +0,00 | 0/3 | 0 | +0,00 | +0,00 |
| 8 | YOLO11m | A → B | +3,71 | 3/3 | 27 | +1,98 | +0,11 |
| 8 | YOLO11m | B → C | +7,44 | 3/3 | 1 | +0,00 | -0,00 |
| 8 | YOLO11m | D → E | +11,38 | 3/3 | -87 | +4,36 | +0,72 |
| 8 | YOLO11m | E → F | +3,04 | 2/3 | 27 | +0,00 | -0,11 |
| 8 | YOLO11m | C → C+V | +0,00 | 0/3 | 0 | +1,44 | +0,00 |
| 8 | YOLO11m | C → C+P | +0,01 | 1/3 | 0 | +0,00 | +0,02 |

## Kiểm tra độ ổn định

Bỏ lần lượt một clip game 9 rồi chọn lại trên ba clip còn lại. Bảng cũng nêu hai lựa chọn phụ, đều xác định trên game 9.

| Detector | Chọn đủ 4 | Bỏ 151 | Bỏ 157 | Bỏ 163 | Bỏ 170 | Ít đổi ID nhất | MOTA cao nhất |
|---|---|---|---|---|---|---|---|
| V7 · YOLO11s | C+V | C+V | F+V | C | C+V | C+V+P | A+V |
| V8 · YOLO26m | C+V | C+V | C+V | C+V | C+V | A+V | A+V |
| YOLO11m | C+V | C+V | C+V | C+V | C+V | A+V | C+V |

## Kết quả từng clip của cấu hình đã chọn

| Game | Clip | Detector | Mã | IDF1 | Δ so A | MOTA | Đổi ID | Đúng đội | Có đội |
|---|---|---|---|---|---|---|---|---|---|
| 9 | 151 | V7 · YOLO11s | C+V | 83,30% | +16,62 | 89,81% | 19 | 99,84% | 99,99% |
| 9 | 151 | V8 · YOLO26m | C+V | 88,43% | +17,97 | 92,22% | 15 | 99,80% | 99,80% |
| 9 | 151 | YOLO11m | C+V | 83,30% | +12,39 | 93,06% | 13 | 99,80% | 99,83% |
| 9 | 157 | V7 · YOLO11s | C+V | 78,39% | +22,16 | 90,78% | 41 | 93,37% | 99,95% |
| 9 | 157 | V8 · YOLO26m | C+V | 84,46% | +28,23 | 89,65% | 39 | 99,50% | 99,83% |
| 9 | 157 | YOLO11m | C+V | 79,79% | +20,08 | 91,16% | 22 | 94,76% | 99,64% |
| 9 | 163 | V7 · YOLO11s | C+V | 72,43% | +8,48 | 88,05% | 60 | 99,36% | 99,87% |
| 9 | 163 | V8 · YOLO26m | C+V | 75,04% | +11,33 | 90,79% | 51 | 99,54% | 99,96% |
| 9 | 163 | YOLO11m | C+V | 71,43% | +6,74 | 91,37% | 35 | 99,53% | 99,75% |
| 9 | 170 | V7 · YOLO11s | C+V | 68,68% | +11,67 | 87,08% | 64 | 92,92% | 99,71% |
| 9 | 170 | V8 · YOLO26m | C+V | 77,56% | +8,82 | 91,81% | 69 | 99,39% | 99,79% |
| 9 | 170 | YOLO11m | C+V | 78,40% | +13,05 | 90,91% | 60 | 94,85% | 99,71% |
| 8 | 136 | V7 · YOLO11s | C+V | 78,43% | +8,40 | 84,46% | 46 | 98,83% | 99,94% |
| 8 | 136 | V8 · YOLO26m | C+V | 80,27% | +9,05 | 90,77% | 40 | 93,60% | 99,37% |
| 8 | 136 | YOLO11m | C+V | 86,21% | +12,81 | 90,85% | 31 | 93,64% | 99,84% |
| 8 | 139 | V7 · YOLO11s | C+V | 74,17% | +13,74 | 88,07% | 70 | 97,83% | 99,51% |
| 8 | 139 | V8 · YOLO26m | C+V | 80,09% | +8,78 | 92,59% | 42 | 97,04% | 100,00% |
| 8 | 139 | YOLO11m | C+V | 80,98% | +9,37 | 91,68% | 43 | 91,13% | 99,83% |
| 8 | 145 | V7 · YOLO11s | C+V | 68,66% | +9,56 | 70,35% | 122 | 95,81% | 97,90% |
| 8 | 145 | V8 · YOLO26m | C+V | 73,21% | +9,30 | 74,60% | 62 | 94,34% | 99,14% |
| 8 | 145 | YOLO11m | C+V | 75,41% | +11,24 | 79,12% | 71 | 94,00% | 97,81% |

## Phương pháp và giới hạn

- Detector V7 best34, V8 YOLO26m epoch 20 và YOLO11m cũ. Ultralytics 8.4.174, PyTorch 2.6.0+cu124, RTX 4060 Laptop, FP16, batch 10, imgsz 1280, confidence 0,25, IoU NMS 0,70. Dự đoán và đặc trưng được tạo lại cho cả 7 clip. Mã SHA-256 của trọng số nằm trong models.json.
- BoT-SORT dùng bù chuyển động sparse optical flow tính trước theo từng clip. Deep-EIoU dùng box quan sát cuối ghép lại với detection ở IoU ≥ 0,95. Bản D tắt cả ba hàm xử lý che khuất cần vector ngoại hình. E và F dùng ngưỡng IoU che khuất 0,5, tương đồng 0,7 và buffer tham số 24. Ngưỡng đã giữ cố định nên đây là cấu hình tốt nhất trong lưới đã thử.
- OSNet x1.0 dùng trọng số SportsMOT. GTA-Link tách rồi nối track ở ngưỡng 0,4. Tính khoảng cách cosine trung bình qua tích vô hướng của hai trung bình vector đơn vị để tránh lặp lại mọi cặp. Không dùng nhãn thật ở bước theo dõi hay phân đội. GTA-Link, phân đội offline và bộ lọc sân dùng quan sát tương lai, chưa đo khả năng chạy trực tiếp.
- Tracking chấm cầu thủ và thủ môn bằng motmetrics 1.4.0, ngưỡng IoU 0,5. Trọng tài không tham gia điểm tracking. Dùng nhãn vai trò từ detector từng khung cho cả hai tracker để kiểm soát biến. Video BoT-SORT cũ dùng nhãn vai trò theo đa số toàn track nên điểm A có thể khác đôi chút.
- Gán đội ban đầu bằng phân cụm màu áo theo clip với seed 42, có lịch sử theo ID. Đúng đội đo trên box cầu thủ đã ghép theo IoU, chọn phép hoán đổi hai nhãn đội tốt hơn trong mỗi clip. Box không rõ đội tính vào mẫu số. Có đội là tỷ lệ được gán nhãn, không bảo đảm đúng. Điểm này không đánh giá nhận diện tên đội giữa hai trận.
- Từng tỷ lệ là trung bình không trọng số giữa các clip. Số lần đổi ID, đứt đoạn, FP và FN là tổng. Không so trực tiếp tổng lỗi của game 9 với game 8 vì số clip khác nhau. Cả hai game đều từng được xem trước. Chỉ có hai trận độc lập, không dùng các frame liền nhau như các mẫu độc lập để kiểm định thống kê.

## Tệp lưu kèm

- [Bảng tương tác](index.html) · [Dữ liệu 504 hàng](all_clips.csv) · [Tổng hợp](summary.csv) · [Chênh lệch theo cặp](paired_deltas.csv) · [Cấu hình khóa](selected.json).
- CSV lưu tỷ lệ từ 0 đến 1, cột delta là sau trừ trước. Mỗi thư mục clip lưu các file track nén. Cột team là nhãn ban đầu, offline là nhãn đã bỏ phiếu, keep đánh dấu box qua lọc sân. Thư mục chosen_tracks chứa kết quả sau khi áp dụng cấu hình chọn.
- Từ thư mục project_GPT chạy các file trong experiments/ablation7 theo thứ tự extract.py, gmc.py, study.py v7, study.py v8, study.py 11m, verify.py, report.py. Dùng bộ nhớ đệm đã lưu hoặc thư mục đầu ra mới cho lần thử khác. Thư viện GTA-Link và Deep-EIoU nằm trong experiments/v8_colab/qa. Không sử dụng trọng số detector QA.

## Kết luận và rủi ro cần lưu khi viết báo cáo

Cả ba detector chọn C+V. V8 đứng đầu IDF1 trên game 9. YOLO11m đứng đầu trên cả ba clip game 8 với cấu hình được khóa trước. Nếu ưu tiên IDF1 theo quy tắc ban đầu, dùng V8 + C+V làm cấu hình chính, giữ YOLO11m + C+V để đối chứng trên trận hoàn toàn mới. V7 nhạy với việc chọn clip hơn. Chưa thay đổi cấu hình mặc định của ứng dụng.

- Thêm GTA-Link vào BoT-SORT + OSNet tăng IDF1 ở 21/21 cặp detector–clip. Mức tăng trên game 8 từ 5,52 đến 7,44 điểm phần trăm. Việc này không đảm bảo giảm số lần đổi ID. YOLO11m + C+V có 145 lần đổi ID so với 117 khi dùng A trên game 8.
- Bỏ phiếu offline trên C tăng độ đúng đội trung bình trên game 8 cho V7, V8, YOLO11m lần lượt 6,55, 3,82 và 1,44 điểm phần trăm. Không suy rộng cho mọi tracker hoặc mọi clip. Kiểm tra phân đội riêng khi cầu thủ hai đội cùng màu hoặc khi góc quay thay đổi.
- Bộ lọc sân làm giảm IDF1 trung bình của C trên game 9 ở cả ba model. Trên game 8 thay đổi chỉ khoảng 0 đến 0,01 điểm phần trăm. Ưu tiên tắt bộ lọc hiện có. Clip 145 cần xem lại trước vì có MOTA thấp nhất trên game 8 ở cả ba bản đã chọn.

### Một ID có thể đại diện nhiều cầu thủ

Kiểm tra bổ sung bằng ghép box một-một mỗi khung hình, IoU ≥ 0,5. Với mỗi ID dự đoán, đếm số box ghép với người thật khác với người xuất hiện nhiều nhất dưới ID đó. Chia tổng số box này cho tổng số box đã ghép cùng game. Đoạn track ngắn dễ có tỷ lệ này thấp nên phải đọc cùng IDF1 và số lần đứt đoạn. Đây là chẩn đoán nội bộ, không phải metric chính thức. Không dùng để chọn lại cấu hình.

| Tỷ lệ box khác người chính trên game 8 | A | F+V+P | C+V |
|---|---:|---:|---:|
| V7 | 6,19% | 24,07% | 12,20% |
| V8 | 6,19% | 21,39% | 10,91% |
| YOLO11m | 5,77% | 16,11% | 9,58% |

C+V giảm lẫn danh tính so với FULL, nhưng vẫn cao hơn A. Trước khi dùng để thống kê cá nhân nên kiểm tra các đoạn nối dài và khi cầu thủ giao nhau. Xem [chẩn đoán từng clip](identity_audit.csv) và [tổng hợp](identity_summary.csv). Cột mixed_ids đếm ID ghép với ít nhất hai người thật, mỗi người tối thiểu 25 khung hình, cộng độc lập theo clip.

### Kiểm tra số liệu

Bộ chấm ban đầu sắp xếp theo frame làm thay đổi thứ tự các nhãn cùng frame. Đã chuyển sang sắp xếp ổn định, chạy rescore.py cho toàn bộ dữ liệu. IDF1 và lựa chọn C+V không đổi. Chỉ dùng các file *_scores.csv đã hiệu chỉnh, không dùng các tệp *_initial.csv. Khi tái lập, chạy identity_audit.py sau khi có selected.json. 
Đã đối chiếu lại 8 trường hợp bao phủ cả 7 clip với bộ chấm gốc của dự án. Các chỉ số khớp trong sai số 1e-7.
