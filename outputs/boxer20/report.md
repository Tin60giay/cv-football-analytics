# Boxer và V8 trên 7 clip

Dùng dự đoán đã chạy trên Colab trong outputs/ball_review/full19 và track người V8 C+V trong outputs/ablation7/chosen_tracks. Không train lại. Mã xử lý tọa độ nằm ở src/cvfootball/boxer_offline.py. Chạy outputs/boxer20/compare.py để tái tính từ cache, render.py để tạo video. Tệp *_CV_*.csv.gz ghép theo frame, mỗi hàng người cùng khung sẽ lặp lại tọa độ bóng. Không đếm theo số hàng.

| Phương án | Game 9 | Game 8 | Gộp |
|---|---:|---:|---:|
|V8 Viterbi 0,05|74,30|78,23|75,99|
|Boxer base|74,71|74,93|74,81|
|Boxer Viterbi 0,05|78,20|77,97|78,10|
|Boxer new|78,68|78,51|78,61|
|Fusion old (ghép với Viterbi cũ)|78,09|80,66|79,20|
|Both new (V8 + Boxer)|78,74|81,48|79,90|

F1 tâm trong 8 px, gộp 4.990 hộp nhãn và tối đa một dự đoán mỗi khung. 5.250 khung, có cả nhiều bóng. Chưa đo đúng bóng thi đấu hay kiểm soát bóng. Boxer base chọn ứng viên cao nhất ≥0,12. Bản cũ dùng Viterbi và nội suy ≤6 khung. Bản mới giữ tối đa 5 ứng viên, dự báo chuyển động bằng vận tốc gần nhất trên đường đi tốt nhất, tăng chi phí vào và ra trạng thái mất bóng, nội suy tối đa 10 khung dưới 40 px mỗi bước. Bản ghép ưu tiên tâm đồng thuận trong 10 px, giảm trọng số ứng viên V8. Xem config.json. Không dùng nhãn để sinh quỹ đạo.

36 cấu hình chỉ chọn theo game 9. Game 8 đã được xem ở các thử nghiệm trước, dùng đối chiếu nội bộ. Bản ghép chỉ nhỉnh hơn Boxer new 0,06 điểm trên game 9. So với Boxer new, bản ghép tăng ở 6 clip nhưng giảm 10,05 điểm tại 170. Chưa thay mặc định. Xem clips.csv, grid.csv, summary.csv. Video 28 giây lấy khung 300–399 mỗi clip. Vùng phóng to đặt theo nhãn đầu tiên có làm mượt để xem, dấu cộng trắng là nhãn, không dùng để chấm thay cho toàn bộ tập.
