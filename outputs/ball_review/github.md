# Trọng số công khai cho nhánh bóng

Ưu tiên **SN-opt và SN** từ [repo SoccerNet-v3D của nhóm tác giả](https://github.com/mguti97/SoccerNet-v3D#weights). Cả ba bản là detector một lớp YOLO11l. Đã tải cả ba từ [GitHub Release v1.0.0](https://github.com/mguti97/SoccerNet-v3D/releases/tag/v1.0.0) vào bộ nhớ, tính SHA-256 và đọc tĩnh metadata trong data.pkl bằng [weights.py](audit/weights.py). Cả ba có imgsz 1280. Các mã băm dưới đây do nhóm dự án tính để tái lập. Chưa chạy suy luận tại máy trong bước rà soát này.

|Tệp tải trực tiếp|Dữ liệu huấn luyện|Số byte|AP50 trên SoccerNet-v3D|AP50 trên ISSIA-3D|
|---|---|---:|---:|---:|
|[SN-opt](https://github.com/mguti97/SoccerNet-v3D/releases/download/v1.0.0/yolo-sn-ball-opt.pt)|SN rồi tinh chỉnh với hộp tối ưu SoccerNet-v3D|51.266.130|0,81|0,39|
|[SN](https://github.com/mguti97/SoccerNet-v3D/releases/download/v1.0.0/yolo-sn-ball.pt)|SoccerNet-v3 train|51.276.498|0,65|0,04|
|[ISSIA-opt](https://github.com/mguti97/SoccerNet-v3D/releases/download/v1.0.0/yolo-issia-ball-opt.pt)|SN rồi tinh chỉnh với hộp ISSIA-3D|153.015.306|Chưa công bố trong bảng|0,65|

[Bảng 2 của Gutiérrez-Pérez và cộng sự](https://arxiv.org/pdf/2504.10106#page=8) báo AP50 cho **phát hiện 2D**, trên 811 ảnh test SoccerNet-v3D có cả góc phát lại và 1.858 ảnh test ISSIA-3D. Dữ liệu camera khác nhau làm thứ hạng thay đổi mạnh. Chưa xác nhận được mức trùng trận giữa SoccerNet-v3 dùng tiền huấn luyện và các clip Tracking nội bộ. Không dùng các điểm trên làm điểm tracking hay điểm 7 clip.

~~~text
a3082fb435a8501ae17cfe4ac78e66ca7041205e115feda344d34d1693064f36  yolo-sn-ball-opt.pt
e8c1a900300893c34bf36c964c5854ed93603470e04a4a8eba73f70e4eea148b  yolo-sn-ball.pt
3842f3823613d5df9c3877f6e005049fc67bd2a14f56fd78b96766e43de9589e  yolo-issia-ball-opt.pt
~~~

Trong Colab, dùng Ultralytics với đầu vào 1280, kiểm tra model.names, lấy ứng viên bóng trước lọc theo thời gian. So sánh với V8 và P2 ở cùng khung, lưu độ tin cậy để thử ngưỡng trên game 9. Giữ game 8 cho kiểm tra sau khi chốt. Chấm AP trước khi áp quy tắc một bóng, vì [kiểm tra dữ liệu](audit/README.md) cho thấy 81 khung có hai bóng thật trong 7 clip. Đánh giá riêng Viterbi và nội suy trên bóng thi đấu đã xác minh.

## Ứng viên dự phòng

* [Box2BoxCam](https://github.com/Thibault-GILLARD/box2boxcam-football-vision) có [trọng số YOLO26s](https://huggingface.co/Totorotibo84/box2boxcam-football-ball-detection/resolve/main/box2boxcam-ball-v1.0.pt). [Tác giả](https://huggingface.co/Totorotibo84/box2boxcam-football-ball-detection) đo trên 396 khung, 219 bóng ở sân phong trào quay bằng điện thoại. Trên bản công khai làm mờ đầu người, đầu vào 960, ngưỡng 0,25, IoU tối thiểu 0,5, tìm đúng 99 bóng và báo nhầm 100 lần. Ưu tiên thấp với hình truyền hình. Chỉ xác nhận có tệp trên kho.
* [Tryolabs](https://github.com/tryolabs/soccer-video-analytics) tự cảnh báo mô hình học quá khớp vài video. [FULBO](https://github.com/varbelaiz/FULBO) có phương án chia ảnh thành ô cho bóng nhỏ nhưng không đưa tệp .pt vào repo. Chưa cần ưu tiên hai repo này.
