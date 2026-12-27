# Vòng 1 — YOLO26s và YOLO26m trên Kaggle 2×T4

Notebook tự chứa: `project_GPT/notebooks/12_yolo26s_yolo26m_parallel_kaggle.ipynb`.
Import file notebook đó, chọn **GPU T4 ×2**, **Internet ON**, rồi **Run All**.
Không cần upload runner, clone project chính hay gắn SoccerNet cũ vào Input.

## Mặc định

- Chỉ YOLO26s và YOLO26m. Mỗi model dùng riêng một GPU, chạy đồng thời, không DDP.
- Fine-tune COCO pretrained, không khởi tạo ngẫu nhiên. Dataset Roboflow v10, 250/43/19 ảnh.
- 50 epoch, imgsz 1280, batch 6/model, AdamW lr0 0.00125, seed 42, workers 2/model.
- Nếu v10 còn trong thư mục tái lập cũ thì dùng lại sau khi kiểm tra; nếu không thì SDK tải đúng v10. Đối chiếu hash từng ảnh/nhãn với manifest trong ZIP YOLOv8x đã nhận.
- Hai head (NMS và end-to-end) đều được đánh giá val/test. Video mặc định dùng head NMS.
- Đánh giá và benchmark chạy lần lượt trên GPU 0 **sau khi cả hai train kết thúc**.
- Video FP16, 3 đoạn ×30 giây/model, tổng 6 video; cùng source và thời điểm đầu clip.
- Giữ ByteTrack và SigLIP→UMAP→KMeans; giới hạn calibration 15 giây đầu và lưu kết quả phân đội theo track, cập nhật mỗi 50 frame. Đây là thay đổi lịch inference so với demo gốc, được ghi trong báo cáo.
- Ellipse dưới chân; ID nhỏ trên đầu, màu theo đội; trọng tài màu cam; chưa phân được đội dùng màu xám.
- Bóng: cùng checkpoint mới, lớp `ball`, vòng/trỏ vàng; không dùng thêm checkpoint bóng, không nội suy bóng khi mất detection.
- Hiện tiến độ epoch trong cell train; chi tiết ở `logs/train_yolo26s.log` và `logs/train_yolo26m.log`.

## Tệp xuất

Cell cuối tạo một ZIP, kiểm tra CRC, hiện link tải tương đối và thử kích hoạt tải tự động.
Nếu trình duyệt chặn JavaScript/tải tự động, bấm link ngay dưới cell. Không thể bảo đảm tự tải trên mọi phiên Kaggle.

ZIP gồm:

- Mỗi model: `best.pt`, `last.pt`, checkpoint periodic mới nhất để resume nếu có, SHA256.
- `results.csv`, `args.yaml`, log, training curves, PR/F1/confusion matrices, ảnh validation.
- Báo cáo HTML/Markdown, bảng CSV/JSON, biểu đồ so sánh, sơ đồ pipeline và thống kê dataset.
- 6 video H.264, ảnh preview, CSV tọa độ/confidence/ID từng frame, video manifest và timing.
- Config, runner, requirements, baseline YOLOv8x lấy từ ZIP đã được kiểm tra.
- `MANIFEST.json` ghi hash, tệp thiếu và trạng thái hoàn tất. Nếu bước nào lỗi, export cuối ghi `PARTIAL_results` thay vì giả báo thành công.

Không đưa API key, private notebook, dữ liệu ảnh gốc, source video, môi trường Python hay cache pretrained vào ZIP.

## Chạy lại / gián đoạn

Cùng `RUN_NAME` và config: model hoàn tất được bỏ qua; model gián đoạn resume từ last.pt còn optimizer.
Đổi config thì dùng `RUN_NAME` mới. Không tự đổi batch/model/độ phân giải khi OOM.
Chạy lại cell cuối chỉ đóng gói và tải; không gọi train hay render video.
Nếu cell trước lỗi, vẫn chạy được cell báo cáo/đóng gói để lấy log và trọng số đang có.
Một worker train lỗi thì notebook chờ worker còn lại, đánh giá phần hoàn tất và tự xuất ZIP một phần.

## Giới hạn kết luận

V10 rất nhỏ và có nhóm tiền tố filename giữa các split; chưa phải test trận độc lập.
Demo video giúp xem lỗi, không tạo ra IDF1/HOTA khi chưa có nhãn track ID.
Baseline YOLOv8x là số CLI làm tròn trong ZIP cũ, khác runtime và eval batch; chênh nhỏ chưa chứng minh model tốt hơn.
Benchmark detector dùng PyTorch batch 1 và CUDA synchronize sau warm-up; không gọi số đó là FPS toàn pipeline hay TensorRT.
Video FPS lưu riêng thời gian calibration, decode/render/write và encode H.264.

Nguồn: https://docs.ultralytics.com/models/yolo26/ ; https://github.com/roboflow/sports/tree/42c80c06b6b65a7f89455b89fe31cdf4c38ba227
