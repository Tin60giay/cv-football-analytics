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
