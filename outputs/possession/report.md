# Ước lượng kiểm soát bóng theo đội trên 7 clip SoccerNet

## Phạm vi

Đánh giá trực quan offline, không chạy lại detector. Dùng track V8 YOLO26m + C+V từ outputs/ablation7/chosen_tracks và tọa độ bóng V8 + Boxer, cấu hình KI (Kalman, RTS và nội suy thích ứng) trong outputs/round2. Dùng KI cho bản thử theo đề xuất gần nhất, không đổi mặc định của dự án. Không dùng nhãn thật để gán bóng. Bộ dữ liệu chưa có nhãn người hoặc đội giữ bóng đã kiểm chứng cho thí nghiệm này. Chưa đo độ chính xác possession.

## Cách tính

* Khung 0–749, 25 fps. Loại trọng tài. Dùng vùng chân ở đáy hộp cầu thủ và vùng thân cho thủ môn. Chia khoảng cách theo chiều cao hộp để xấp xỉ ảnh hưởng phối cảnh. Không quy đổi sang mét. Ngưỡng 0,53 chiều cao, siết còn 0,43 khi tọa độ là nội suy. Lấy trung vị tốc độ ảnh đã bù camera trong 3 khung. Bỏ qua bóng nhanh trên 0,24 chiều cao mỗi khung nếu khoảng cách lớn hơn 0,13. Khi hai đội cách nhau dưới 0,12 về điểm khoảng cách, để trạng thái tranh chấp.
* Cần cùng ID, đội và vai trò ở ít nhất 3 trong 7 khung quanh thời điểm đang xét. Chỉ đánh dấu ID khi có ứng viên ngay tại khung đó. Mũi tên và vòng xanh lá chỉ người có khả năng giữ bóng. ID là mã track trong clip, không phải số áo. Vòng xanh dương là đội A (0), cam là B (1), xám chưa gán. Vòng bóng trắng là quan sát đã xử lý, hồng là nội suy.
* Nối hai lần kiểm soát cùng đội cách nhau tối đa 51 bước (tối đa 50 khung trống), cùng ID thì tối đa 16 bước. Không nối nếu mất bóng, tranh chấp, chưa rõ đội của người giữ, có phiếu đối phương, hoặc vận tốc ảnh trên 60 px mỗi khung. Chỉ cộng cho đội và không gán ID bên trong khoảng nối. Trạng thái pass và carry là giả định, không dùng làm số đường chuyền thành công.
* Tỷ lệ A = 100 × thời gian A / (thời gian A + thời gian B). Tính lũy kế và đặt lại ở mỗi clip. Không hiển thị tỷ lệ trước khi có dữ liệu. Thời gian chưa rõ hiển thị riêng. Nhãn A/B do phân cụm trong từng clip, không mặc định cùng CLB giữa các clip.
* Hạn chế gồm bóng đứng yên trước giao bóng, bóng chết, bóng phụ sau lưới ở 136, bóng bổng, khuất chân, mất ID và thủ môn chưa xác định đội. Chưa phát hiện tiếng còi hay tự loại thời gian bóng chết. Chưa đủ căn cứ suy ra tỷ lệ kiểm soát bóng toàn trận. Dùng cả khung tương lai, không phải thời gian thực.

## Kết quả ước tính

|Mốc video|Clip|A (s)|B (s)|Chưa rõ (s)|A %|B %|Đã gán %|
|---|---|---:|---:|---:|---:|---:|---:|
|00:00|151|20,64|0,80|8,56|96,27|3,73|71,47|
|00:30|157|1,04|8,44|20,52|10,97|89,03|31,60|
|01:00|163|3,60|4,28|22,12|45,69|54,31|26,27|
|01:30|170|12,52|0,36|17,12|97,20|2,80|42,93|
|02:00|136|0,00|3,20|26,80|0,00|100,00|10,67|
|02:30|139|8,64|0,76|20,60|91,91|8,09|31,33|
|03:00|145|1,80|0,16|28,04|91,84|8,16|6,53|

5.250 khung. Gán trực tiếp cả ID và đội 1.358 khung (54,32 s), thêm 260 khung chuyền giả định và 38 khung giữ cùng ID (11,92 s). Tổng 1.656 khung đã gán đội (66,24 s, 31,54%). 3.594 khung chưa rõ (143,76 s), bao gồm 109 khung có ID mà không rõ đội. Đây là độ phủ. Ví dụ B đạt 100% ở 136 chỉ vì 3,20 s có thể gán đều thuộc B. Cần kiểm chứng thủ công độc lập theo trạng thái đội A, B, tranh chấp, bóng chết, không thể xác định và đối chiếu ID theo thời gian.

## Tái lập và kiểm tra

Dùng Python của dự án, lần lượt chạy estimate.py, render.py, verify.py trong thư mục này. Các tệp số clip CSV chứa từng khung, summary.csv tổng hợp, events.csv chứa mốc video tính bằng giây và ID để rà lại. Video tổng Ball_Possession_VAR.mp4 và từng VAR_ID.mp4. Bản dựng không có âm thanh. Kiểm tra số khung, thời lượng, tính tổng thời gian, ràng buộc ID, tỷ lệ và các khung cuối clip bằng verify.py.
