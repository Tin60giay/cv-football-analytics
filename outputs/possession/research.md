# Tài liệu cho Ball Possession V2

Ghi chú nghiên cứu, chưa triển khai hay đo V2. Số liệu V1 xem [báo cáo](report.md). 1.656/5.250 khung gán được đội. Chưa có nhãn kiểm soát bóng độc lập.

| Nguồn | Ý tưởng và giới hạn |
|---|---|
| [FIFA In Contest](https://www.fifatrainingcentre.com/en/resources-tools/football-language/in-contest/in-contest.php) | Tranh chấp gồm cả bóng tự do sau phá bóng, cản phá hay bật ra nếu chưa bên nào kiểm soát. Mất dấu kỹ thuật để riêng. |
| [Tryolabs](https://github.com/tryolabs/soccer-video-analytics), [giải thích](https://tryolabs.com/blog/2022/10/17/measuring-soccer-ball-possession-ai-video-analytics) | Xác nhận đổi đội qua nhiều khung liên tiếp để chống đổi nhầm vì bóng bật. V1 đã lọc ID 3/7 khung. V2 thử xác nhận ở cấp đội, tránh giữ đội cũ vô hạn. |
| [Link & Hoernig 2017](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0179953) | Phân biệt hành động với bóng, sở hữu cá nhân và kiểm soát. Dùng thời lượng, vận tốc, gia tốc, khoảng cách và áp lực đối thủ. Không chuyển trực tiếp ngưỡng mét sang pixel. |
| [Sarkar và cộng sự 2022](https://digitalcommons.isical.ac.in/journal-articles/3275/) | Ghép sự kiện bóng rời và tới cầu thủ bằng mạng luồng. Tỷ lệ dựa trên số đường chuyền khác tỷ lệ thời gian dự án cần. |
| [PathCRF](https://github.com/hyunsungkim-ds/pathcrf) | Có trọng số saved/100 đến saved/140 theo README. Học chuỗi người giữ và đường bóng giữa hai người từ quỹ đạo cầu thủ Sportec. Cần kiểm tra hệ tọa độ và cầu thủ ngoài ảnh trước khi dùng trên SoccerNet. |
| [SkillCorner](https://github.com/SkillCorner/opendata) | Dữ liệu tham khảo có possession.player_id, group và cờ is_detected của cầu thủ. Không dùng làm nhãn chuẩn cho 7 clip. |

## Đề xuất thử nghiệm

Gán nhãn thủ công các đoạn liên tục gồm cả chuyền, phá bóng, tranh chấp, bóng chết và khuất bóng. Tách A, B, tranh chấp, bóng chết, không xác định. Chỉ đánh dấu cá nhân khi có bằng chứng. So sánh V1, thêm xác nhận đổi đội, thêm suy luận đường chuyền hai chiều, thêm trạng thái tranh chấp. Chọn trên game 9, kiểm tra nội bộ game 8. Đo độ phủ, F1 từng trạng thái và sai lệch tỷ lệ theo điểm phần trăm từng clip. Khi tính tỷ lệ ba phần dùng mẫu số A + B + tranh chấp, công bố riêng thời gian bóng chết và không xác định. Không gộp A/B giữa clip.
