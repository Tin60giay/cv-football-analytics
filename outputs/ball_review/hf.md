# Bốn checkpoint nhận diện bóng trên Hugging Face

Kiểm tra ngày 25/12/2026 bằng tải ẩn danh theo commit cố định. Cả bốn tệp đều trả HTTP 200 và khớp SHA-256 trong metadata LFS. Đã kiểm tra tĩnh metadata, không nạp model hay chạy suy luận trong bước này. Khớp hash xác nhận đúng bản công bố, không chứng minh độ tin cậy hoặc chất lượng.

| Nguồn | Tệp | Đầu vào | Byte | SHA-256 |
|---|---|---|---:|---|
| [boxerab](https://huggingface.co/boxerab/gst-python-ml-football) | [ball11n.pt](https://huggingface.co/boxerab/gst-python-ml-football/resolve/6ff6c36efe5d319d53dde44b2a93377caba74172/ball11n.pt) | YOLO11n 1280, lớp 0 ball | 5.567.578 | f0c1041f43806454083ad851fe2fbb3db48bc3d51a42430be219a22bedbb1714 |
| [martinjolif](https://huggingface.co/martinjolif/yolo-football-ball-detection) | [yolo-football-ball-detection.pt](https://huggingface.co/martinjolif/yolo-football-ball-detection/resolve/63666b30e2a4973e089c982769f146af54530750/yolo-football-ball-detection.pt) | YOLO11n 1280, lớp 0 ball | 5.535.706 | fb37942448e7de08745e8aab148d0794f680a738ddd55e5f17abe9ab2d6313fb |
| [acatorcini](https://huggingface.co/acatorcini/yolov9-soccer-ball) | [v9b_best.onnx](https://huggingface.co/acatorcini/yolov9-soccer-ball/resolve/b30df5abc9f3eda4a9d326d953be12b3541a14b4/v9b_best.onnx) | YOLOv9 1280×1280, FP32, batch 1 cố định, chưa NMS, lớp 0 ball | 45.250.216 | 9fd2031e5bced9dff47a48bae8c6809dd56493124ef8924ae28a3ce26a17a441 |
| [Totorotibo84](https://huggingface.co/Totorotibo84/box2boxcam-football-ball-detection) | [box2boxcam-ball-v1.0.pt](https://huggingface.co/Totorotibo84/box2boxcam-football-ball-detection/resolve/c3ef1ef0ac742f6d49454c1e05e1eac3f979540d/box2boxcam-ball-v1.0.pt) | YOLO26s 960, sports ball | 20.324.478 | e09bb50954997082f96cdf139f737f6e656cb4d55b99c655b35fe57449e4df2c |

Ưu tiên boxerab và martinjolif vì gần điều kiện quay truyền hình. Hai model cùng kiến trúc, cùng kích thước huấn luyện. Theo [boxerab](https://huggingface.co/boxerab/gst-python-ml-football), ball11n.pt học 40 epoch trên 15.357 ảnh, gồm SoccerNet v3 H250 và dữ liệu martinjolif. Tác giả báo cáo AP50 70,1% trên H250 test. Chưa xác minh trùng trận với SoccerNet Tracking game 8 hoặc 9 nên chỉ nên xem là kết quả thử nội bộ. Bộ này có các tệp football.onnx cho bốn lớp, không phải bản ONNX của ball11n.pt.

Theo [martinjolif](https://huggingface.co/martinjolif/yolo-football-ball-detection), AP50 là 89,1% trên 125 ảnh với 125 bóng. Không so ngang với boxerab hoặc kết quả F1 tâm trên SoccerNet. Chênh lệch dữ liệu và thước đo đủ lớn để phải chấm cùng ảnh trước khi xếp hạng.

Hai lựa chọn sau hướng tới sân nghiệp dư, góc máy biên. Tác giả [box2boxcam](https://huggingface.co/Totorotibo84/box2boxcam-football-ball-detection) nêu rõ giới hạn với bóng nhỏ và chưa huấn luyện trên truyền hình.
