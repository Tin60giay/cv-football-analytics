# Vòng 7 · Tìm thủ môn và gán đội tự động

[Video trước và sau](comparison.mp4) · [Chỉ số tổng hợp](summary.csv) · [Kết quả 13 clip cũ](segments_old.csv) · [Kết quả 3 clip mới](segments_new.csv) · [Mã nguồn](../../experiments/round7)

**Kết quả chính.** Trên 16 clip có nhãn (12.000 khung), tìm đúng 7.520/8.005 lượt thủ môn, tăng 2.104 lượt so với vòng 6. Trong đó 6.968 lượt đúng cả đội. Tất cả 552 lỗi gán đội trong số đã nhận đúng nằm ở M116. Một lỗi suy hướng đội trong clip có thể làm sai cả chuỗi. Giữ V8 C+V mặc định, dùng phiên bản segments để rà offline.

## Đối chiếu

| Tập | Lượt chuẩn | Đúng vai trò V6 → V7 | F1 V6 → V7 | Đúng cả vai trò và đội V7 |
|---|---:|---:|---:|---:|
| 7 clip gốc, nằm trong nhóm 13 bên dưới | 3.341 | 2.554 → 3.132 | 81,82 → 95,62% | 3.132 |
| 13 clip cũ | 6.256 | 4.381 → 5.838 | 79,35 → 95,14% | 5.286 |
| 3 clip mới | 1.749 | 1.035 → 1.682 | 64,71 → 96,56% | 1.682 |
| Tổng | 8.005 | 5.416 → 7.520 | 76,06 → 95,45% | 6.968 |

Precision thủ môn V7 bằng 7.520/7.752 = 97,01%. Recall bằng 7.520/8.005 = 93,94%. Đúng đội trên số nhận đúng là 6.968/7.520 = 92,66%. Tỷ lệ tìm đúng kèm đúng đội trên mọi nhãn là 6.968/8.005 = 87,05%. Đây là số lượt theo khung. Các lượt liên tiếp của cùng người không độc lập. Chưa có gán đội thủ môn tự động ở vòng 6. Cột combined dòng v6 trong CSV là phép đối chứng áp dụng bộ gán mới lên vai trò cũ.

| Clip | Chuẩn | Đúng V6 | Đúng V7 | Đúng kèm đội V7 |
|---|---:|---:|---:|---:|
| GSR 033 | 520 | 475 | 479 | 479 |
| GSR 052 | 452 | 0 | 411 | 411 |
| GSR 091 | 668 | 657 | 657 | 657 |
| GSR 051 | 200 | 0 | 180 | 180 |
| GSR 032 | 474 | 149 | 427 | 427 |
| M116 | 601 | 546 | 552 | 0 |
| M151 | 319 | 305 | 304 | 304 |
| M157 | 508 | 449 | 475 | 475 |
| M163 | 314 | 283 | 290 | 290 |
| M170 | 709 | 625 | 661 | 661 |
| M136 | 445 | 45 | 403 | 403 |
| M139 | 514 | 496 | 503 | 503 |
| M145 | 532 | 351 | 496 | 496 |
| M067 mới | 627 | 607 | 608 | 608 |
| M103 mới | 424 | 422 | 422 | 422 |
| GSR 053 mới | 698 | 6 | 652 | 652 |

M067 và M103 là hai trận mới so với vòng 6, game 4 và 6. Cả hai thuộc gói huấn luyện V8. [GSR 053](SNGS-053.jpg) ngoài gói train này, nhưng thuộc game 3 đã có 051 và 052, bắt đầu ở 18:25 hiệp hai. Clip này đóng góp 646/647 lượt tăng trên nhóm mới. Không diễn giải điểm gộp là hiệu quả trên các trận chưa từng thấy. Video RF ngoài SoccerNet có [mẫu AI rà ảnh](rf_review.csv), nhận đúng 9/9 lượt thủ môn đã xem, so với 7/9 trước đó. Không có nhãn đội và không tính vào bảng.

## Thí nghiệm vai trò

Không dùng P7, mã màu áo hay ID thủ môn theo clip. Dùng dự đoán V8, OSNet, GTA-Link, phân đội vòng 6 và tọa độ chân NBJW có sẵn. Giữ nguyên hộp và ID. Đo chung ba lớp người bằng Hungarian trên ảnh với IoU ≥ 0,5. F1 = 2 × đúng / (số nhãn + số dự đoán).

| Phương pháp | F1 trên 16 clip |
|---|---:|
| V5 gốc | 74,50% |
| V6 consensus | 76,06% |
| Giữ tất cả nhãn GK ban đầu khi sửa vai trò | 74,50% |
| Bỏ phiếu theo ID | 76,10% |
| Bổ sung vị trí gần cầu môn | 89,31% |
| Bổ sung độ lệch màu áo, phiếu yếu | 89,31% |
| Kiểm tra lại vị trí từng khung (local) | 89,96% |
| Tách đoạn khi track đứt hoặc nhảy vị trí (segments) | 95,45% |

Bước màu áo không tăng điểm riêng trên mẫu này. Xác định ứng viên theo tỷ lệ phiếu GK, độ gần khung thành, tần suất là người gần cầu môn nhất và độ khác màu Lab so với hai đội. Khi khoảng trống vượt 10 khung hoặc vị trí nhảy hơn 14 m, chỉ tách đoạn cho quyết định vai trò. Chọn tối đa một ứng viên mỗi phía mỗi khung. Ước lượng phía phòng ngự dựa trên trung vị theo thời gian của chênh lệch tâm, biên và trung vị vị trí dọc sân giữa hai nhóm cầu thủ. Khi thiếu hình học dùng vị trí trên ảnh. Gán GK theo phía sân từng đoạn. Sau suy luận mới dùng nhãn cầu thủ ngoài sân gôn để ánh xạ A/B với left/right một lần mỗi clip. Không dùng nhãn thủ môn để chọn hướng.

[Đối chứng cũ](old.csv) và [mới](fresh.csv) thử 7 cách gán đội trên cùng 6.877 lượt đúng của bản local. Chọn tâm gần nhất trên sân đúng 4.555, tâm gần nhất trên ảnh 5.133, hướng theo tâm ảnh 5.352, theo biên sân 5.864, theo trung vị vị trí 5.324, theo tâm sân 6.336 và kết hợp 6.336. Không có bằng chứng cách kết hợp hơn hướng tâm sân trên mẫu này.

## Mức độc lập và lỗi còn lại

- Khóa bản local trên 033/052/091 trước khi chấm 3 clip mới. Sau khi thấy lỗi trên 051 và M170, bổ sung segments. Đã xem điểm local M067 trước khi khóa segments, nên M067 không mù hoàn toàn. Xem [khóa ban đầu](locked.json) và [mã băm bản tách đoạn](segments.sha256). Trên ba clip mới, local đạt 97,13% F1, cao hơn segments 96,56%. Bản tách đoạn tìm thêm nhiều thủ môn trên tập cũ nhưng kém local 11 lượt ở 053.
- [M116](M116.jpg) là pha phạt góc. Hướng suy ra từ bố trí cầu thủ không khớp nhãn đội của thủ môn. Cần kiểm tra hướng phòng ngự ở đoạn dài hơn hoặc để chưa xác định khi các đội dồn về một đầu sân. Không sửa tay để nâng điểm.
- Cầu thủ bị gán trọng tài giữ ở 173 lượt. Trọng tài bị gán cầu thủ tăng 415 → 432 trên 16 clip. Một số nhãn thủ môn bị loại sẽ trở về cầu thủ chưa rõ đội. Chưa thay mặc định.
- [Chấm lại 5 clip chiến thuật cũ](tactical.csv) theo quy trình vòng 5. 052 có 638 khung đo được hai nhóm thay vì 537, heatmap 91,46 → 92,54%, IoU bao lồi 76,85 → 82,69%. 051 giữ 379 khung, heatmap 82,78 → 83,82%. Thống kê nhóm tiếp tục loại thủ môn.
- Video minh họa 5 giây mỗi clip theo thứ tự 052, 051, M170, M116, M067, M103, 053. Chọn đoạn có nhiều nhãn thủ môn để quan sát. Điểm số dùng toàn bộ 750 khung mỗi clip.

## Tái lập

Từ gốc project dùng Python .venv và cache vòng 4–6. Chạy prepare.py và prepare.py pitch để lấy dữ liệu, tính GMC, C+V và NBJW. Tệp M067, M103, SNGS-053 nằm cùng cache datasets/bench5 và outputs/bench5. Sau đó chạy các lệnh bên dưới với đường dẫn experiments/round7/ trước tên tệp. CSV kết thúc bằng _segments.csv là đầu ra bản tách đoạn. _selected.csv và _audit.csv chỉ thuộc bản local đầu tiên.

```
evaluate.py old SNGS-033 SNGS-052 SNGS-091 SNGS-051 SNGS-032 M116 M151 M157 M163 M170 M136 M139 M145
evaluate.py fresh M067 M103 SNGS-053
second.py segments_old SNGS-051 M170 M116 M145 SNGS-052 SNGS-033 SNGS-091 SNGS-032 M151 M157 M163 M136 M139
second.py segments_new M067 M103 SNGS-053
summary.py
tactical.py
rf.py
preview.py
```
