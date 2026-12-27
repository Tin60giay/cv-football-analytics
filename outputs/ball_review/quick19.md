# Thử nhanh 25/12/2026 trên Colab L4

Ngắt huấn luyện P2 theo yêu cầu, progress.json epoch 8. Không tự train tiếp. Không dùng GPU local để test. Giữ nguyên nhánh người V8 + C+V. Kiểm soát bóng còn là ý tưởng. Ưu tiên demo bóng bằng checkpoint P2 đã có và nội suy ngắn nếu chạy thêm detector được. Chưa chốt thay cấu hình.

420 khung 300–359 (0-based) của mỗi nhóm clip 151,157,163,170,136,139,145 (60 mỗi clip). Tổng 416 hộp GT. Cùng imgsz 1280, conf ≥ 0,12, chọn 1 hộp điểm cao nhất mỗi khung. Ghép tâm ≤8 px ở 1920×1080. Tối đa 1 TP mỗi khung, giữ mọi GT. Nội suy tuyến tính giữa hai tâm cách nhau dưới 40 px mỗi bước, lấp tối đa 6 khung. Không chạy Viterbi. Không xác minh bóng đang thi đấu. Không so trực tiếp với AP50 hoặc với WASB trên 3000 ảnh. Gộp cả validation và kiểm tra nội bộ, không báo như điểm chính thức.

|Nguồn|Gap|TP|Dự đoán|F1 %|
|---|---:|---:|---:|---:|
|V8|0|309|378|77,83|
|V8|6|327|401|80,05|
|P2|0|312|370|79,39|
|P2|6|332|393|82,08|
|Gộp theo confidence|0|324|394|80,00|
|Gộp theo confidence|6|333|405|81,12|

Colab notebook 17 ô 10–12, chỉ chạy các ô đánh giá. MyDrive/CVFootball_V8/quick19.zip và ball19.py. Script gốc mặc định toàn bộ, ô 10 giới hạn 300:360 và V8, P2. Để chạy lại trong phiên mới cần khôi phục script vào /content, mount Drive, cung cấp data.zip đúng đường dẫn và cài ultralytics 8.4.174. SHA256 P2 37d24a691df6f19f77352f335ec6b5c73e6f494206ddc12f68486e51df27dd0f. V8 f683b1010e14ca18e753b18437bd206fd0b889582cb23a17546c7f4c084db218.

Xem audit/README.md, papers.md, wasb/report.md. Roboflow local dừng giữa lượt, RF.json không đủ 7 clip.

## Bổ sung Colab ô 13–15 cùng 420 khung

Roboflow Sports checkpoint demo football-ball-detection.pt SHA256 678fbad05134f19c5094cb8d273812ec9c6691228180d46832551ecf99ed2912. 4 ô 1000×580 chồng lấn, letterbox 640 vuông, không gộp hộp trùng, FP32. Không xác nhận cùng run với bài báo. Drive quick19_RF.json.

|Nguồn|Số khung trúng top 1 / top 5 từ conf 0,025|F1 chọn cao nhất + nội suy 0,12|Viterbi + nội suy 0,12|Viterbi + nội suy 0,05|Viterbi + nội suy 0,08|
|---|---|---:|---:|---:|---:|
|V8|317 / 354|80,05|82,78|82,74|82,84|
|P2|326 / 367|82,08|82,68|85,26|84,59|
|Roboflow|239 / 267|64,27|70,45|68,83|69,66|
|P2 + Roboflow|298 / 363|73,24|80,99|81,64|81,84|

Viterbi giữ tối đa 5 ứng viên mỗi khung, log(conf/ngưỡng), chi phí min(4,d/65) và 0,55 khi chuyển trạng thái mất bóng. Nội suy tâm ≤6 frame, dưới 40 px mỗi bước. P2 tại 0,05 chọn cao nhất + nội suy chỉ 80,54%. Viterbi cùng 0,05 đạt 350 TP trên 405 dự đoán và 416 GT. Chọn và chấm trên cùng mẫu nhỏ, thử nghiệm sơ bộ, chưa triển khai. Nếu cần tiết kiệm thời gian suy luận thử dùng V8 duy nhất ở 0,12.
