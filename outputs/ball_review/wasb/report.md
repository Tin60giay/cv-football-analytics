# WASB và TrackNetV2 trên SoccerNet game 9

Ngày 25/12/2026, chạy trên RTX 4060 Laptop của dự án. Đã thử hai checkpoint soccer do nhóm [WASB công bố](https://github.com/nttcom/WASB-SBDT/blob/main/MODEL_ZOO.md), chưa tinh chỉnh. Kết quả này chưa ủng hộ việc thay nhánh bóng bằng một trong hai trọng số.

| Checkpoint | Dự đoán | Đúng ≤8 px | P@8 | R@8 | F1@4 | F1@8 | F1@12 | F1@8 nội suy ≤3 | F1@8 nội suy ≤6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WASB | 978 | 248 | 25,36% | 8,89% | 6,74% | 13,16% | 15,66% | 14,17% | 15,25% |
| TrackNetV2 | 766 | 162 | 21,15% | 5,81% | 4,56% | 9,11% | 10,40% | 10,49% | 10,53% |

Mẫu gồm toàn bộ 3.000 ảnh 1920×1080 từ SNMOT-151, 157, 163 và 170, với 2.790 hộp bóng. Cộng gộp TP, số dự đoán và tổng GT trước khi tính F1 = 2 TP / (số dự đoán + số GT). Mỗi khung dự đoán tối đa một tâm, ghép với tâm GT gần nhất trong ngưỡng. Nếu lệch ngưỡng thì vừa bỏ sót GT vừa dự đoán sai. Không dùng GT để tạo dự đoán. Chưa đánh giá game 8.

Điểm yếu lớn nhất là bỏ sót và nhận nhầm vật ở xa bóng. Trên những khung có GT lẫn dự đoán, 598/955 dự đoán WASB và 493/722 dự đoán TrackNetV2 cách tâm gần nhất hơn 100 px. Nới nhẹ ngưỡng ghép khó cải thiện nhiều. Trong 4 clip, trung vị chiều rộng hộp bóng từng clip là 17, 16, 12, 13 px, tương ứng chỉ khoảng 3–5 px sau thu ảnh.

[Bài báo, mục 4.1 và bảng 2](https://arxiv.org/pdf/2311.05237) dùng sáu video đồng bộ của cùng một trận, bốn video huấn luyện và hai video kiểm tra, với tâm bóng do tác giả gán lại. Kết quả 88,3% F1@4 px của WASB trên bộ đó không cho biết độ chính xác trên SoccerNet. Sai nhãn tác giả nêu ở mục 4.1 liên quan bộ Soccer khác, không thể dùng làm bằng chứng cho SoccerNet. Chênh lệch miền dữ liệu có thể quan trọng, nhưng chưa tách riêng ảnh hưởng góc máy, chuyển động, kích thước bóng, chuẩn nhãn và ngưỡng.

## Tái lập

- Mã gốc trong upstream, commit 923462cacdeb3353b84ddebdedb3f4b7a8553b0f. SHA-256 của wasb.pt là d0369572807c2baf751880d6cdf3cce9fc6283fa8d153f18af6baf4e64d2646c, track.pt là 68d69ddc10bc065763cef09e9cfa3c8f545b4b9506a7edfb8d0ea79daa49f599.
- Chạy benchmark.py rồi interpolate.py bằng Python môi trường .venv. Dùng model gốc với cấu hình mặc định, 3 ảnh RGB liên tiếp bên nhau theo kênh, bước 3, 512×288, normalize ImageNet, CUDA AMP. Mã chuyển tiếp tự viết dùng OpenCV đọc ảnh, lọc vùng liên thông sigmoid >0,5 và tính tâm có trọng số, ưu tiên tổng xác suất lớn nhất trong bán kính 300 px từ dự đoán khung trước theo [mã tracker](https://github.com/nttcom/WASB-SBDT/blob/main/src/trackers/online.py). Đánh giá này không chạy bộ chấm chính thức của tác giả.
- Nội suy tuyến tính chỉ cho khoảng trống có hai đầu và vận tốc trung bình dưới 50 px/khung. Đây là thí nghiệm độc lập, chưa áp Viterbi. Kết quả chi tiết trong predictions_512.csv, scores_512.csv và interpolation.csv.
- Nếu còn thời gian, ưu tiên kiểm tra mức bổ sung ứng viên đúng khi detector chính bỏ lỡ, rồi thử tinh chỉnh theo bộ ba khung liền nhau trên các trận train tách biệt. Không chọn lại cấu hình dựa trên game 8.

## Dự phòng khi thiếu bóng

Lấy quỹ đạo V7 cũ đã lưu tại experiments/v8_screen/cache/*_ball_trajectory.csv và chấm lại cùng F1 theo tâm 8 px trên game 9. V7 đơn lẻ có 1.796 lần đúng trên 2.633 dự đoán, F1 66,24%. Chỉ điền vào khung trống bằng WASB cho thêm 99 lần dự đoán nhưng chỉ 13 lần đúng, F1 giảm xuống 65,52%. TrackNetV2 cho thêm 73 dự đoán với 11 lần đúng, F1 còn 65,76%. Cột new trong fallback.csv đếm tất cả khung model bổ sung dự đoán đúng khi V7 sai hoặc thiếu, kể cả khung đã có dự đoán V7 nên không điền. Mốc đối chiếu này sử dụng quỹ đạo cũ, không đại diện cho V8 hoặc P2 mới.
