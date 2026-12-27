# Vòng 10 · Tách và nối lại Track ID

[Ba cấu hình trên hai trận mới](test.csv) · [Ví dụ](examples.jpg) · [Từng liên kết](audit.csv) · [19 clip cũ](seen.csv) · [Sáu phương án](dev.csv) · [Mã](../../experiments/round10)

## Kết quả trên hai trận mới

Giữ nguyên V8 YOLO26m + C+V mặc định. Bản global giúp giảm phân mảnh so với vòng 9, nhưng tăng 167 lượt lẫn người. So với C+V, IDF1 gộp chỉ nhích 0,07 điểm phần trăm và một trận giảm. Chưa đủ cơ sở dùng mặc định cho thống kê cá nhân.

| Chỉ số | C+V | Vòng 9 | Vòng 10 |
|---|---:|---:|---:|
| IDF1 Tottenham – Arsenal | 77,31% | 76,55% | 76,84% |
| IDF1 Liverpool – Manchester United | 84,52% | 84,52% | 85,26% |
| IDF1 gộp | 80,55% | 80,13% | 80,62% |
| ID dư | 85 | 90 | 84 |
| ID dư có ít nhất 5 lượt | 44 | 45 | 41 |
| Người nhận nhiều ID / người ghép được | 34/41 | 34/41 | 34/41 |
| Lượt đổi ID giữa hai lần ghép | 225 | 225 | 221 |
| Lượt lẫn người trên 17.046 cặp | 947 | 634 | 801 |
| Tổng ID đầu ra | 72 | 90 | 81 |

1.264 khung, 17.672 lượt nhãn và 18.017 dự đoán được chấm. Trung bình đều hai trận đạt 80,92% / 80,53% / 81,05%. So với vòng 9, số ID dư giảm 6,67%, lượt lẫn người tăng 26,34%. So với C+V, lượt lẫn người giảm 15,42%. Không chỉnh lại sau khi chấm.

![Ví dụ ghép hai đầu đoạn](examples.jpg)

Chín liên kết mới có 4 cặp cùng nhãn ở hai đầu, 1 cặp khác nhãn và 4 cặp chưa đủ bằng chứng. Ảnh minh họa hai ca cùng nhãn và một cảnh báo màu đỏ. GT là ID trong dữ liệu, không phải số áo. [Kiểm tra tác động](impact.csv) lần lượt bỏ từng liên kết, giữ nguyên các liên kết khác.

Ở Tottenham – Arsenal, nối ID 61 với 136 làm tăng 161 trong 167 lượt lẫn người dù hai đầu cùng nhãn 3. ID 61 ghép nhãn 3 trong 161 lượt. ID 136 ban đầu ghép nhãn 3 trong 55 lượt ở khung 287–343, sau đó ghép nhãn 9 trong 368 lượt ở khung 344–712. Vấn đề là đổi người bên trong đoạn, không thể phát hiện chỉ bằng so hai đầu. Ngược lại, nối 329 với 330 đem lại 29 lượt đúng danh tính. Ưu tiên tiếp theo là phát hiện đổi người trong đoạn liên tục trước khi ghép và kiểm tra trên nguồn mới.

Đã kiểm tra 21 clip giữ nguyên hộp và cột ngoài ID, không có hai hộp cùng ID trong một khung. Công cụ áp dụng độc lập khớp đầu ra cả hai trận mới. Kiểm thử A–B–A, từ chối khi ngoại hình khác và một đoạn đơn đều đạt. Chạy thêm experiments/round10/impact.py sau bước test để tái lập bảng tác động.

## Dữ liệu và cách đo

Hai clip [SportsMOT validation](https://huggingface.co/datasets/MCG-NJU/SportsMOT/tree/main) ở 25 fps, Tottenham – Arsenal (v_ITo3sCnpw_k_c011, 776 khung) và Liverpool – Manchester United (v_i2_L4qquVg0_c009, 488 khung). [Ảnh hai trận](sources.jpg). Mã video nguồn không trùng SportsMOT train hoặc ba nguồn vòng 9. [Kiểm tra CRC](overlap.csv) không thấy JPEG trùng với 11.725 CRC ảnh train V8. Chưa loại trừ ảnh mã hóa lại hoặc trùng dữ liệu tiền huấn luyện. OSNet dùng trọng số SportsMOT. Đây là kiểm tra độc lập với khâu chọn thuật toán trên hai đoạn ngắn, chưa đại diện cả trận.

Giữ các hộp, vai trò và kết quả phân đội V8 C+V. Đánh giá như vòng 9, loại dự đoán trọng tài. IDF1 ghép một đối một toàn clip theo số lượt IoU ≥ 0,5. Điểm gộp cộng số lượt đúng danh tính rồi nhân hai và chia tổng số nhãn cùng dự đoán. Các chỉ số sau dùng ghép Hungarian từng khung như vòng 9.

- ID dư (extra) cộng số ID dự đoán khác nhau của mỗi người đã ghép trừ một, theo từng clip. stable_extra chỉ xét ID có ít nhất 5 lượt ghép với người đó. multi đếm người nhận nhiều ID. Đây là phép đo phân mảnh danh tính, khác số lần mất rồi bắt lại mục tiêu trong MOT.
- Lượt lẫn người (minority) đếm các lượt ghép khác người phổ biến nhất của từng ID dự đoán. Cột changes đếm đổi ID giữa hai lượt ghép liên tiếp của một người. Cột ids đếm mọi ID đầu ra, gồm cả trọng tài.
- Kiểm tra liên kết dùng tối đa 20 lượt ở mỗi đầu đoạn trước khi ghép. Cần ít nhất 3 lượt cùng nhãn và 80% số lượt ghép đồng thuận ở mỗi bên. Nhãn chỉ dùng để chấm. Hai đầu khác nhãn là cảnh báo, cùng nhãn cũng chưa bảo đảm toàn chuỗi đúng.

## Chọn phương án

Trên game 9, IDF1 trung bình C+V 81,37%, tách vòng 9 đạt 82,00%. Thử 6 phương án nối gồm chỉ nối trong ID gốc, ngưỡng chặt, kiểm tra độ dài và chuyển động, bản thường, ngưỡng rộng và ghép toàn cục với khoảng chờ dài. Bản global đạt 82,83%, giảm ID dư 144 → 133 và có 2.057 lượt lẫn người so với 1.985 vòng 9 và 4.273 C+V. Chọn theo IDF1 trung bình game 9 với hai điều kiện giảm ID dư so với vòng 9 và giảm lẫn người so với C+V. Game 8 loại khỏi bước chọn. [Khóa mã và hai clip thử](locked.json) trước khi chấm.

Bản global giữ bước tách vòng 9. Xét các đoạn không chồng thời gian, cách tối đa 180 khung. Dùng GMC đưa điểm chân và vận tốc về cùng ảnh, chuẩn hóa theo chiều cao hộp. Kiểm tra độ nhảy, tỷ lệ chiều cao, độ lệch màu Lab và khoảng cách cosine OSNet. Ưu tiên hai đoạn cùng ID GTA-Link ban đầu. Tối ưu tổng điểm bằng Hungarian với tối đa một đoạn trước và sau, cho phép bỏ trống. Dùng vị trí ảnh bù camera vì hai trận mới không có cache hiệu chỉnh sân. Không dùng nhãn hoặc số áo nhập tay để nối.

Trên 19 clip đã xem, IDF1 gộp C+V / vòng 9 / vòng 10 là 77,32% / 77,57% / 78,16%. ID dư 643 / 743 / 670. Lượt lẫn người 14.332 / 9.186 / 9.701. Kết quả này có cả dữ liệu đã dùng khi phát triển.

## Tái lập

Từ gốc project dùng Python .venv, cần cache vòng trước cho các clip cũ. Hai lệnh đầu dùng lại bộ tải và suy luận vòng 9, có thể bỏ qua nếu đủ cache.

~~~text
experiments/round9/fetch9.py v_ITo3sCnpw_k_c011 v_i2_L4qquVg0_c009
experiments/round9/prepare.py v_ITo3sCnpw_k_c011 v_i2_L4qquVg0_c009
experiments/round10/study10.py dev
experiments/round10/study10.py seen
experiments/round10/study10.py test
experiments/round10/audit10.py overlap
experiments/round10/audit10.py
experiments/round10/checks.py v_ITo3sCnpw_k_c011 v_i2_L4qquVg0_c009
~~~

Áp dụng riêng bằng apply10.py tracks.csv feature.npy gmc.npy new.csv. Cần đúng thứ tự dòng đặc trưng 6 chiều màu và 512 chiều OSNet, GMC cùng độ phân giải, frame bắt đầu từ 0. Tệp *_tracks.csv lưu base_id, motion_id và track_id cuối. Tệp *_links.csv ghi từng liên kết, cột a và b là chỉ số dòng.

