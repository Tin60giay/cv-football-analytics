# Vòng 4 · Từ track V8 đến sơ đồ sân và cấu trúc đội hình

[Mở trang xem 7 clip](index.html) · [Ví dụ 157](157.mp4) · [Tọa độ](players.csv) · [Chỉ số từng đội](shape.csv) · [Tổng hợp](summary.csv)

Trên 210 giây video, hệ thống dựng được sơ đồ sân trong 190,16 giây (4.754/5.250 khung, 90,55%). Có 119,88 giây (2.997 khung, 57,09%) đo được đồng thời hai nhóm. Đây là độ phủ của thuật toán trên hai trận đã xem. Chưa có nhãn tọa độ độc lập để đo độ chính xác theo mét.

| Clip | Mốc giữ / 151 | Có sơ đồ / 750 | Đo cả hai nhóm / 750 | Trung vị sai số khớp mốc (px) |
|---|---:|---:|---:|---:|
| [151](151.mp4) | 128 | 696 | 547 | 1,52 |
| [157](157.mp4) | 146 | 731 | 426 | 1,55 |
| [163](163.mp4) | 135 | 668 | 447 | 1,45 |
| [170](170.mp4) | 147 | 750 | 648 | 1,53 |
| [136](136.mp4) | 132 | 653 | 316 | 1,33 |
| [139](139.mp4) | 125 | 637 | 378 | 1,57 |
| [145](145.mp4) | 126 | 619 | 235 | 1,46 |

## Cách đọc

- Hình bên trái có các vạch sân xanh chiếu ngược để so với vạch trắng thật. Vòng dưới chân biểu thị đội theo track. Thủ môn và người chưa rõ đội được tô xám, loại khỏi thống kê. Không dùng bóng hoặc P7 thủ công.
- Sơ đồ dùng sân tham chiếu 105 × 68 m. Gốc ở trên trái, x tăng sang phải và y tăng xuống dưới. Lấy giữa cạnh dưới hộp làm điểm chân, bỏ điểm sát đáy ảnh hoặc ngoài sân. Tệp players.csv giữ cả dòng không định vị được với x_m, y_m để trống. u,v theo ảnh 960 × 540, hộp gốc theo ảnh 1920 × 1080. Frame bắt đầu từ 0, tốc độ 25 fps.
- Với 4–10 cầu thủ mỗi đội, dấu cộng là trung bình vị trí, rộng là khoảng biến thiên y, sâu là khoảng biến thiên x, diện tích là diện tích bao lồi. Biểu đồ tính khoảng cách Euclid giữa hai tâm khi có đủ hai nhóm. Các số đo biến động theo vùng camera quan sát, chưa thể suy ra sơ đồ 4-3-3 hay chiến thuật toàn đội.
- Mật độ cộng các vị trí hợp lệ theo khung của từng đội, làm mượt Gaussian (σ ≈ 2,67 m), dùng chung cực đại trong clip và thang căn bậc hai. Loại nhóm trên 10 cầu thủ ở 51 khung clip 145 và 1 khung clip 170 khỏi mật độ và chỉ số đội hình. Vẫn giữ track để kiểm tra. Camera có thể quan sát khu vực này lâu hơn khu vực khác. Không gộp nhãn A/B giữa các clip.
- Chọn ID trên trang xem để theo dõi quỹ đạo, chỉ nối các khung liên tiếp. Có thể nối nhầm ID hoặc sai màu đội. Không dùng làm thống kê cá nhân chính thức.

## Hiệu chỉnh và kiểm tra

Dùng hai mạng single-view của [No Bells, Just Whistles](https://github.com/mguti97/No-Bells-Just-Whistles/releases/tag/v1.0.0) qua mã [SoccerNet Game State](https://github.com/SoccerNet/sn-gamestate). Chạy FP16 trên GPU, lấy mốc mỗi 5 khung và khung cuối. Phần ước lượng homography dùng RANSAC riêng, không chạy toàn bộ pipeline 3D của tác giả. Chưa đối chứng PnLCalib hoặc TVCalib.

Trong [1.057 khung mốc](anchors.csv), 972 khung đạt kiểm tra hình học bằng điểm trực tiếp. Chỉ khi thất bại mới thêm giao điểm đường sân, nâng lên 977 khung. Sau kiểm tra đồng thuận theo thời gian còn 939 mốc. Chuyển các lưới điểm về cùng góc nhìn bằng ma trận bù chuyển động camera đã lưu của V8. Nội suy giữa hai mốc cách nhau tối đa 15 khung nếu trung vị sai lệch lưới không quá 3 m. 3.815 khung dùng nội suy, 496 khung bị ẩn. Cột fit_px đo trên các điểm đã dùng để khớp, không đo sai số vị trí cầu thủ.

[Kiểm tra hình ảnh](audit.csv) lấy mỗi 12 khung khi có sơ đồ. Trong 401 mẫu, trung vị tỷ lệ pixel vạch chiếu cách vùng sáng ít bão hòa có tương phản cao không quá 5 px là 94,60%. Dịch vạch 30 px theo cả hai trục và cuộn biên cho trung vị 19,87%. Vạch quảng cáo và áo trắng cũng có thể được tính. Chỉ dùng chỉ báo này để tìm khung cần xem lại.

[Bốn khung cần rà](review.jpg) theo thứ tự trái sang phải, trên xuống dưới gồm 136 tại 4,80 s, 151 tại 22,08 s, 145 tại 29,76 s và 145 tại 24,48 s. Có lệch đường giữa sân, vòng tròn hoặc đường biên kể cả khi hệ thống vẫn hiển thị sơ đồ. Clip 145 ít thời gian thấy đủ cả hai đội nhất. Cần nhãn vị trí độc lập và trận mới trước khi đánh giá sai số theo mét.

## Độ ổn định của bản đồ nhiệt

[Kết quả 14 cặp đội và clip](stability.csv) · [Mã đo](../../experiments/tactics4/stability.py)

Chia khung có sơ đồ thành 939 khung mốc và 3.815 khung nội suy. Với từng đội trong từng clip, tạo hai bản đồ mật độ theo cùng cách như video, trước khi tô màu. Chuẩn hóa mỗi bản đồ về tổng 1 rồi cộng giá trị nhỏ hơn tại từng ô. Độ chồng lấp trung vị 98,28%, thấp nhất 94,03% (151, đội A), cao nhất 99,01% (170, đội B). Chạy experiments/tactics4/stability.py sau analyse.py để tái lập.

Đây là kiểm tra độ nhạy với cách lấy mẫu. Các khung gần nhau, cùng track và phép nội suy phụ thuộc khung mốc. Làm mượt cũng có thể che sai lệch nhỏ. Hai bản đồ có thể lệch cùng hướng. Chưa có bản đồ nhiệt tham chiếu độc lập.

## Tái lập

Từ gốc project, chạy lần lượt bằng Python trong .venv các tệp [infer.py](../../experiments/tactics4/infer.py), analyse.py, render.py, page.py và verify.py --video trong experiments/tactics4. Có thể bỏ infer.py nếu giữ đủ 14 JSON. Mã dùng dữ liệu soccer_v8.zip, track C+V và gmc trong outputs/ablation7, plugin calibration có sẵn, FFmpeg local và font Arial trên Windows. Không train lại. Hai tệp trong weights lấy từ release v1.0.0 ở trên có SHA-256 như sau.

- SV_kp 7EA78FA76AAF94976A8ECA428D6E3C59697A93430CBA1A4603E20284B61F5113
- SV_lines 2751242917F8C0F858A396E0CFE4521BE39FE07BF049590EB21714526ACECAC1
