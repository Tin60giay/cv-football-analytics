# Nhận diện và theo dõi bóng từ một camera

**Ưu tiên thử WASB Soccer bước 3 và YOLOv8x chia ô bên cạnh V8 và P2.** WASB đọc chuyển động qua ba khung hình, còn chia ô giúp bóng nhỏ giữ được nhiều điểm ảnh hơn. Đây là đề xuất thí nghiệm. Các điểm dưới đây do tác giả công bố, chưa phải kết quả trên 7 clip của dự án.

## Mô hình có thể thử ngay

[Bài WASB, bảng 1–2](https://arxiv.org/pdf/2311.05237#page=7) và [kho trọng số](https://github.com/nttcom/WASB-SBDT/blob/main/MODEL_ZOO.md) có chung bộ Soccer. Nhóm tác giả gán nhãn bóng lại trên sáu góc máy đồng bộ của **một trận**, dùng bốn góc để học và hai góc để kiểm tra (5.999 khung hình, 1920×1080, 25 fps). Mỗi lượt dự đoán dùng một góc máy. Điểm này chưa chứng minh khả năng chuyển sang trận mới hay camera truyền hình lia nhanh.

| Mô hình | F1 tâm (%) | AP tâm (%) | Khung hình/giây theo bài |
|---|---:|---:|---:|
| [WASB Soccer](https://drive.google.com/file/d/1pg0MpMtKZ6ziYEr4oyfKYPOO3hjLw94l/view), bước 3 | 88,3 | 83,6 | 55,7 |
| WASB Soccer, bước 1 | 88,2 | 86,2 | 23,6 |
| TrackNetV2 do nhóm WASB huấn luyện | 86,6 | 77,2 | 66,0 |
| MonoTrack do nhóm WASB huấn luyện | 85,2 | 78,6 | 58,0 |

WASB nhận ba ảnh 512×288 và trả ba bản đồ xác suất. Bước 3 xử lý từng nhóm rời nhau. Bước 1 trượt mỗi lần một ảnh, tăng AP 2,6 điểm nhưng không tăng F1 trong bảng trên. Đo lại tốc độ trên Colab vì bài dùng máy chủ 4 V100.

**Cẩn thận khi so điểm.** [Hậu xử lý](https://github.com/nttcom/WASB-SBDT/blob/main/src/detectors/postprocessor.py) biến đổi tâm về tọa độ ảnh gốc. [Bộ chấm](https://github.com/nttcom/WASB-SBDT/blob/main/src/utils/evaluator.py) yêu cầu sai số tâm [dưới 4 px](https://github.com/nttcom/WASB-SBDT/blob/main/src/configs/runner/eval.yaml). Khi thấy bóng nhưng đoán lệch, mã chỉ tăng FP1. Nếu bộ chấm nội bộ tăng cả FP và FN thì hai F1 khác định nghĩa. AP này cũng khác AP tính theo IoU hộp của YOLO.

[Roboflow](https://roboflow.com/blog/tracking-ball-sports-computer-vision) dùng video Bundesliga lấy mẫu 3 khung hình/giây, chia 2×2, kéo từng ô thành 640×640, huấn luyện YOLOv8x 50 epoch. Nhóm báo cáo mAP50 92,5% và mAP50–95 57,0%. Mã mô hình là `football-ball-detection-rejhg/4`. Nên thử đúng kích thước ô trước, sau đó thử chồng lấn để kiểm tra bóng sát ranh giới và gộp các hộp trùng. Đo cả thời gian xử lý bốn ô.

## Điều học được từ các công trình khác

- [MOT4MOT, SoccerNet 2023](https://arxiv.org/pdf/2308.16651#page=2) báo AP50 95% và AP50–95 71% cho YOLOv8l riêng bóng. Họ dùng 2.084 khung hình học, lọc nhãn theo độ khớp với mô hình COCO ở IoU > 0,7 và chỉ dùng 200 khung hình kiểm tra được xem thủ công để xác thực. Cách lọc có nguy cơ bỏ mất bóng khó. Có thể thử giữ ứng viên ở confidence 0,05 trước Viterbi. Cửa sổ làm trơn 51 khung hình và ngưỡng 100 px của họ cần kiểm tra riêng ở cú sút và đổi hướng.
- [WASB-DSC, JSAI 2025, bảng 6](https://www.jstage.jst.go.jp/article/pjsai/JSAI2025/0/JSAI2025_3Win5103/_pdf/-char/en#page=4) giảm từ 1,5 triệu xuống 0,3 triệu tham số. Cùng bước 3 trong thí nghiệm này, F1 Soccer giảm từ 86,7% xuống 85,4%. Chỉ ưu tiên nếu thiếu tài nguyên.
- [TOTNet, CVIU 2026](https://rbouadjenek.github.io/assets/pdf/YCVIU_104657.pdf) có [mã và trọng số](https://github.com/AugustRushG/TOTNet) cho các môn dùng vợt. Nên học cách chấm riêng bóng rõ, che một phần, che kín và ra ngoài ảnh. Chưa thấy trọng số bóng đá được xác thực. [Thử nghiệm TrackNetV3 trên SoccerTrack](https://playbox.co.jp/technology/tracknetv3) chỉ kiểm tra 25 mẫu và mô hình có thể trả tâm ngay cả khi sai xa. Chưa đủ cơ sở ưu tiên hơn WASB.

## Thí nghiệm ít tốn thời gian nhất

1. Giữ nguyên V8 + C+V cho người. Lưu tối đa 5 ứng viên bóng mỗi khung hình của từng nguồn, quy về ảnh gốc và giữ số thứ tự khung hình. Đo tỷ lệ có ít nhất một ứng viên đúng trong top 1 và top 5 ở cùng ngưỡng tâm. Nếu top 5 thấp, ưu tiên chia ô hoặc bổ sung nguồn. Nếu top 5 cao nhưng top 1 thấp, ưu tiên chọn quỹ đạo.
2. Trên game 9 (151, 157, 163, 170), so từng nguồn độc lập, thêm Viterbi có trạng thái mất bóng, rồi thử nội suy 0, 2, 4, 6 khung hình. Chặn nội suy qua cắt cảnh. Chỉ thử kết hợp khi nguồn thứ hai cứu được nhiều khung hình nguồn thứ nhất bỏ sót. Hiệu chỉnh điểm từng nguồn trước khi gộp.
3. Khóa cấu hình rồi kiểm tra game 8 (136, 139, 145). Báo F1 theo tâm ở 4, 10, 20 px trên ảnh 1080p, precision, recall, tỷ lệ báo nhầm khi bóng vắng, chuỗi mất bóng dài nhất và tốc độ. Chấm riêng vị trí nội suy. Hai trận đã xem chỉ cho kết quả nội bộ.
4. Nếu thử kiểm soát bóng, gán nhãn thủ công vài đoạn tranh chấp, chuyền và bóng bay. Báo cả độ chính xác đội giữ bóng và tỷ lệ thời gian dám gán đội. Cho phép trạng thái chưa rõ. Độ chính xác phân đội cầu thủ không đo được chất lượng kiểm soát bóng.
