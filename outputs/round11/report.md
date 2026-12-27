# Vòng 11 · Đổi người khi track vẫn liên tục

[Video chậm 0,25×](comparison.mp4) · [Hai cầu thủ theo từng khung](pair.csv) · [Điểm 21 clip cũ](seen.csv) · [Điểm trận mới](test.csv) · [Mã nguồn](../../experiments/round11)

## Kết luận và trận độc lập

**Giữ V8 YOLO26m + C+V mặc định.** Vòng 11 sửa được ca ID 136 đã xem. Trên trận TeamTrack mới, bản khóa không kích hoạt lần nào và cho cùng kết quả như vòng 10.

| TeamTrack | IDF1 C+V | IDF1 vòng 10 và 11 | ID switch theo motmetrics vòng 10 và 11 |
|---|---:|---:|---:|
| 1.680–1.710 giây | 77,02% | 77,24% | 83 |
| 1.710–1.740 giây | 62,23% | 62,00% | 130 |
| Gộp | 69,72% | 69,72% | 213 |

Trên 1.500 khung và 34.500 lượt nhãn, số lượt đúng danh tính là 23.362 cho C+V và 23.361 cho vòng 10 lẫn 11. Lượt lẫn người tương ứng 2.624 và 2.650. Cả hai đoạn thuộc cùng một trận. Không có bằng chứng bản mới cải thiện theo dõi ở góc toàn cảnh.

[Chẩn đoán sau chấm](sustained.csv) tìm 24 điểm nghi đổi người trong cùng ID vòng 10 trên trận mới. Tại hai khung liên tiếp, nhãn ghép thay đổi và mỗi nhãn xuất hiện ít nhất 6 trong 10 lượt phía mình. Đây là dấu hiệu theo ghép hộp, có thể gồm lỗi ghép khi che khuất. Không điểm nào có cực đại OSNet đủ điều kiện sơ bộ trong ±4 khung. Trong 19 cực đại sơ bộ toàn trận, khoảng cách lớn nhất chỉ 0,129 so với ngưỡng khóa 0,24. Chưa điều chỉnh theo tập này. Nên thử thêm hướng chuyển động tương đối giữa hai người khi giao nhau và kiểm tra trên trận khác.

Trên clip c011, số ID switch theo motmetrics giảm 101 → 99. Tổng 21 clip cũ vẫn 2.698 vì M145 và GSR 052 mỗi clip tăng một. Đã đối chiếu IDF1 độc lập bằng motmetrics, kiểm tra không trùng ID trong khung và giữ nguyên hộp trên 23 clip. Bốn kiểm thử trong test_switches.py đều đạt.

## Tottenham – Arsenal, clip c011

![Trước và sau khi hai người giao nhau](comparison.jpg)

Đây là ca đã dùng để phát triển. ID 136 của tracker gốc đã được ghép vào ID 61 ở vòng 10. Tại khung 344, ID đó chuyển từ cầu thủ áo đỏ (nhãn 3) sang áo trắng (nhãn 9). Vòng 11 tách tại khung 344, giữ ID 61 cho áo đỏ khi xuất hiện lại từ khung 345, trả ID 37 cho áo trắng. Không tạo thêm hộp để lấp khung vắng. Số nhãn là định danh dữ liệu trong clip, không phải số áo.

| Chỉ số c011 | Vòng 10 | Vòng 11 |
|---|---:|---:|
| IDF1 | 76,84% | 79,10% |
| Lượt lẫn người | 593 | 368 |
| ID dư theo người | 54 | 53 |
| Đổi ID giữa hai lượt ghép | 117 | 115 |

Trên 21 clip đã xem, IDF1 gộp tăng 78,38% → 78,44%, lượt lẫn người giảm 10.502 → 10.276 và ID dư giữ ở 754. Riêng c011 đóng góp 225/226 lượt giảm. Chỉ có bốn điểm tách chính. Theo phiếu trong 12 lượt mỗi phía (ít nhất 4 phiếu và 75% đồng thuận), c011 khung 344 đúng, M145 khung 120 tách nhầm một người và IDF1 M145 giảm 74,11% → 72,56%. Hai điểm còn lại ở c011 khung 493 và GSR 052 khung 25 chưa đủ phiếu. Các liên kết lân cận cũng có thể đổi khi giải lại bài toán ghép.

## Phương pháp

Giữ nguyên V8 YOLO26m, OSNet, BoT-SORT và GTA-Link. Sau bước tách vòng 9, tìm cực đại cục bộ của khoảng cách cosine giữa hai trung bình OSNet ở 12 lượt trước và sau một cặp khung liên tiếp. Kiểm tra thêm 8 lượt ngoài cùng mỗi phía để giảm ảnh hưởng do che khuất. Bản both yêu cầu cùng ID thô, khoảng cách ít nhất 0,24 và 0,192, hộp chồng nhau IoU từ 0,12, độ tin cậy thấp nhất dưới 0,65 và có track khác bắt đầu hoặc kết thúc gần điểm giao nhau. Hai lần tách cùng đoạn cách nhau ít nhất 24 khung. Xét lại các đoạn lân cận bị nối qua khoảng trống trên 10 khung, cấm nối trực tiếp qua điểm vừa tách rồi chạy lại ghép toàn cục vòng 10. Không thay hộp, vai trò hay đội.

[So sánh 11 phương án](dev.csv) trên 18 clip cũ, loại game 8 khi chọn. Bản both có IDF1 trung bình cao nhất, 78,10% so với 77,98% ở vòng 10. Trên game 9 giữ nguyên 82,83%. [Khóa mã và danh sách kiểm tra](locked.json) trước khi chấm trận mới. Không dùng nhãn để suy luận. Ca 136 đã xem khi thiết kế phương pháp.

## Nguồn và cách chấm

Dùng [TeamTrack của Scott và cộng sự](https://atomscott.github.io/TeamTrack/) qua [TrackBench](https://huggingface.co/datasets/trackbench/teamtrack). Hai đoạn F_20220220_1_1680_1710 và F_20220220_1_1710_1740 thuộc test, liên tiếp trong **một trận** ngoài các nguồn đã dùng để chọn thuật toán. Mỗi đoạn 750 khung, 25 fps, 23 nhãn người mỗi khung. Chấm riêng từng clip, không nối ID qua ranh giới clip. Đã xem kích thước, phạm vi nhãn và ảnh mẫu để chuẩn bị đầu vào. Chưa kiểm tra được mọi nguồn tiền huấn luyện. Không so trực tiếp điểm tuyệt đối giữa các bộ dữ liệu.

[Camera toàn cảnh cố định](pano.jpg) có ảnh 6.500 × 1.000. Chia bốn vùng rộng 1.755 px có chồng lấn, detector 1.280 px, giữ hộp theo vùng chứa tâm và đưa về tọa độ ảnh gốc. Dùng phép biến đổi camera đồng nhất thay cho sparseOptFlow. Mọi bản dùng chung bảng hộp và đặc trưng. Chấm nhãn người TeamTrack, loại dự đoán trọng tài theo quy trình vòng 9. Khác biệt góc nhìn và phạm vi nhãn là giới hạn khi diễn giải.

IDF1 ghép một đối một toàn clip với IoU ≥ 0,5. IDF1 gộp tính trên tổng số lượt. Lượt lẫn người đếm lượt ghép khác người phổ biến nhất trong từng ID. ID dư cộng số ID ngoài ID đầu tiên của từng người ghép được. Cột changes dùng Hungarian theo khung và đếm đổi ID giữa các lần ghép, có thể cách nhau nhiều khung. [Bảng kiểm tra clip cũ](seen_switches.csv) và [trận mới](test_switches.csv) tách riêng đổi ID ở khung liền nhau, đổi người trong cùng ID và số ID switch theo motmetrics. Không coi các phép đếm này là tương đương.

## Tái lập

Dùng Python .venv từ gốc project. Các tệp dưới đây nằm trong experiments/round11. Cần cache các vòng trước để chạy dev, seen và video.

~~~text
fetch11.py
prepare11.py F_20220220_1_1680_1710 F_20220220_1_1710_1740
study11.py dev
study11.py seen
study11.py test
verify.py
verify.py test
misses.py
preview.py
~~~

Dùng riêng apply11.py tracks.csv feature.npy gmc.npy new.csv cho C+V. Cần 6 chiều màu và 512 chiều OSNet theo đúng thứ tự dòng, ma trận camera 2 × 3 từng khung bắt đầu từ 0. Không ghi đè tệp có sẵn. Trong *_final.csv, base_id, motion_id, r10_id và track_id tương ứng C+V, vòng 9, 10 và 11. Tệp *_peaks.csv lưu ứng viên, *_audit.csv lưu các lần tách và *_links.csv lưu các liên kết.

