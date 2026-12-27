# V8 | Sàng lọc trước khi huấn luyện

## Kết luận

Ưu tiên thử bộ chọn quỹ đạo path3 cùng detector bóng chuyên biệt. Giữ V7 làm phương án dự phòng. Cần kiểm tra SNMOT-170 và một trận mới trước khi thay cấu hình mặc định. Chưa có cơ sở đổi tracker chỉ vì số lần đổi ID giảm.

## Kết quả chạy trên máy

Dùng cùng dự đoán YOLO11s best34 đã lưu của V7, không chạy lại GPU. 7 clip 1080p × 750 frame, 25 FPS. Game 9 dùng bốn đoạn 151, 157, 163, 170. Game 8 dùng ba đoạn 136, 139, 145 đã xem trước đây. Mỗi bộ chỉ đại diện một trận. Không suy rộng thành điểm thi chính thức. Các nhánh chạy độc lập, chưa đo khi kết hợp.

| Chọn bóng | F1 game 9 | F1 game 8 | Precision game 8 | Recall game 8 |
|---|---:|---:|---:|---:|
| V7 | 52,41% | 57,52% | 63,09% | 53,80% |
| Chỉ lấy quan sát V7 | 52,26% | 57,68% | 73,80% | 49,39% |
| Top 1 từ 0,15 | 53,12% | 61,26% | 69,47% | 56,13% |
| Quỹ đạo, không nội suy | 53,91% | 63,10% | 72,97% | 56,76% |
| Quỹ đạo, tối đa 3 frame | 54,40% | 63,64% | 72,68% | 57,75% |
| Quỹ đạo, tối đa 6 frame | 54,45% | 63,17% | 70,93% | 58,08% |

Chọn path3 để thử tiếp vì gần bằng path6 trên game 9 và cần nội suy ít hơn. Đây là lựa chọn thăm dò sau khi xem cả hai trận. Bộ giải offline tối ưu tổng điểm tin cậy và trừ chi phí dịch chuyển giữa các ứng viên liên tiếp. Có trạng thái bỏ trống. Nội suy tuyến tính khi hai đầu cách nhau dưới 40 pixel mỗi bước. Chỉ dùng cho cảnh liên tục. Cần tách cảnh, điều chỉnh khoảng cách theo độ phân giải và FPS nếu đổi video. Không đánh giá realtime.

F1 bóng tính theo box ở IoU ≥ 0,5. Tối đa một dự đoán mỗi frame, khớp với tối đa một nhãn. 81 frame của 136 có hai nhãn bóng. Giữ cả hai trong mẫu số recall, chưa xác định bóng nào đang thi đấu. Các tỷ lệ là trung bình theo clip. Số đếm là tổng. F1 không so trực tiếp với AP.

- 170 có 335/600 frame chứa ít nhất một ứng viên đúng trong CSV. Path3 chỉ chọn đúng 160 lần, V7 đúng 216. F1 giảm 32,51% xuống 24,17%. Cần xem lại ứng viên cạnh tranh và cơ chế bỏ trống. Chưa xác định nguyên nhân từ hình ảnh.
- 136 chỉ có 308 frame có ứng viên đúng cho 818 nhãn. Nếu chỉ chọn từ box gốc và giữ một bóng, recall tối đa 37,65%. Đây là lý do cần cải thiện detector. Giới hạn này không áp dụng cho nội suy hay detector khác.

| Xử lý người | Game 9 | Game 8 | Quyết định |
|---|---|---|---|
| Nối tối đa 4 frame khi cùng ID, đội, vai trò, cảnh và dịch chuyển nhỏ | IDF1 61,78 → 61,80%. Đổi ID 174 → 158 | IDF1 63,03 → 63,01%. Đổi ID 213 → 196. Box sai 2.008 → 2.083 | Giữ tắt mặc định |
| Bỏ phiếu có trọng số theo ID, yêu cầu đồng thuận 90% | Đúng đội 97,56 → 97,44% | 89,56 → 91,36% | Cần kiểm tra thêm trên trận mới |

IDF1 tính cho cầu thủ và thủ môn theo code V7. Độ đúng đội chỉ xét box cầu thủ khớp, cho phép hoán đổi tên hai đội trên từng clip. Bỏ phiếu dùng nhãn đội trước bước tinh chỉnh và trọng số bằng độ tin cậy detector nhân độ tin cậy đội. Không dùng GT chọn dự đoán.

## Nghiên cứu và cách áp dụng

| Nguồn | Điều đáng thử | Trạng thái |
|---|---|---|
| [Xuất thông tin 3D từ truyền hình bóng đá](https://doi.org/10.1016/j.imavis.2006.04.001) | Viterbi chọn chuỗi vị trí bóng qua nhiều frame | Đã thử hàm điểm tự thiết kế, không tái tạo phần 3D |
| [StrongSORT](https://github.com/dyhBUPT/StrongSORT) | Khôi phục khoảng mất dấu | Đã thử nội suy tuyến tính có điều kiện, chưa chạy AFLink hay GSI gốc |
| [From Broadcast to Minimap, CVPRW 2025](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Golovkin_From_Broadcast_to_Minimap_Achieving_State-of-the-Art_SoccerNet_Game_State_Reconstruction_CVPRW_2025_paper.pdf) | Dùng nhiều quan sát khi phân đội. Có thể thêm tọa độ sân khi hiệu chuẩn được camera | Đã thử bỏ phiếu theo ID, chưa chạy toàn kiến trúc |
| [GTATrack, SoccerTrack 2025](https://github.com/ron941/GTATrack-STC2025) và [Broadcast2Pitch, SoccerNet GSR 2025](https://github.com/yinmayoo185/SoccernetGSR) | Deep-EIoU, nối tracklet toàn clip, ReID và rà soát vai trò. V7 đã có OSNet và nối đoạn | Đối chứng tiếp theo trên cùng detections và vector ReID. Chưa chạy hai repo nguyên bản |
| [Roboflow Sports](https://github.com/roboflow/sports/blob/main/examples/soccer/main.py) và [DeepBall](https://github.com/egonferri/deepball_reimplementation) | Detector bóng riêng và đặc trưng đa tỉ lệ. Thử nhánh P2 có sẵn của dự án với ảnh toàn cảnh, crop có ngữ cảnh và mẫu âm | Chưa train. Không mặc định bật slicing vì báo cáo V7 ghi nhận F1 giảm trên 120 ảnh |
| [TOTNet](https://arxiv.org/abs/2508.09650) và [mã nguồn](https://github.com/AugustRushG/TOTNet) | Mô hình hóa che khuất theo thời gian, phù hợp nếu lỗi còn tập trung ở bóng mất dấu | Chưa chạy. Bài báo đánh giá tennis, cầu lông, bóng bàn. Cần chuyển dữ liệu và train cho bóng đá |
| [YOLOE-26](https://docs.ultralytics.com/models/yoloe) | Đối chứng zero-shot với prompt cố định và thử mask lọc nền áo | Chưa chạy. Nhãn box hiện có đủ để đánh giá detection, chưa đủ để chấm mask |

## Thứ tự thử GPU tiếp theo

1. Đóng băng trận đánh giá độc lập trước khi chọn ngưỡng. Soát ánh xạ lớp theo tên vì V7 và notebook 14 có thứ tự lớp khác nhau.
2. Chạy V7 và YOLO26m fine-tune trên cùng split. Lưu dự đoán thô, thời gian detector, thời gian toàn pipeline và cấu hình. Thử YOLOE-26x trên cùng ảnh nếu đủ ngân sách.
3. So sánh detector bóng chung và chuyên biệt, mỗi loại chạy với V7 và path3. Đo AP của detector riêng với F1 sau chọn bóng. Kiểm tra 170, cờ biên, giày, bóng khuất và cảnh không có bóng.
4. Giữ nguyên box người khi so tracker. Đo IDF1, số lần đổi ID, false positives, độ đúng đội và tốc độ. Chỉ ghép các nhánh thắng vào lần chạy cuối.

## Chạy lại

- Colab CPU mở notebooks/15_v8_screen_colab.ipynb rồi Run all. Đã nhúng bảng dự đoán và nhãn nội bộ, không cần gửi thêm video. Không công khai notebook chứa dữ liệu. Bước cài motmetrics cần Internet. Chưa chạy trực tiếp trên Colab.
- Từ gốc project_GPT chạy .venv/Scripts/python.exe experiments/v8_screen/screen.py. Dùng prepare.py để tạo lại cache từ ZIP SoccerNet và CSV V7, package.py để tạo lại notebook.
- summary.csv tổng hợp, clips.csv theo clip, coverage.csv đếm khả năng tìm thấy bóng trong các box gốc. Môi trường local dùng numpy 1.26.4, pandas 2.3.3, scipy 1.16.2, motmetrics 1.4.0.
