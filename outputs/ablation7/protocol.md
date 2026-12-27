# Quy ước chấm trước khi xem bảng tổng hợp

- Dùng 750 khung liên tiếp đầu tiên của mỗi clip ở 25 fps. Chọn riêng cho mỗi detector trên game 9 (151, 157, 163, 170). Khoá lựa chọn vào selected.json trước khi tổng hợp game 8 (136, 139, 145). Game 8 đã xem trước nên đây chỉ là kiểm tra nội bộ.
- Tối đa hóa trung bình IDF1 không trọng số của 4 clip. Khi bằng nhau, ưu tiên độ đúng đội cao hơn rồi ít đổi ID hơn, MOTA cao hơn, ít bước hơn. Tách riêng phương án ít đổi ID nhất và phương án MOTA cao nhất để nêu đánh đổi. Không dùng số liệu game 8 để đổi cấu hình.
- A BoT-SORT, B A + OSNet, C B + GTA-Link, D Deep-EIoU không đặc trưng ngoại hình, E Deep-EIoU + OSNet, F E + GTA-Link. Mỗi dòng thử bốn tổ hợp của vote (phân đội offline) và pitch (lọc sân). Tất cả đều có gán đội ban đầu. ID chỉ có nghĩa trong một clip, một mô hình và một cấu hình.
- Một mẫu dự đoán từ mỗi detector cho mỗi frame được dùng lại cho cả 24 tổ hợp. Chỉ tính cầu thủ và thủ môn ở IoU ≥ 0,5. Phân đội chỉ trên các box cầu thủ ghép được, chọn hoán vị tốt hơn giữa hai nhãn đội cho mỗi clip. Không biết đội vẫn tính vào mẫu số. Báo thêm tỷ lệ có nhãn đội.
- Điểm tỷ lệ lấy trung bình theo clip, đếm số lần đổi ID, đứt đoạn, bỏ sót và nhận thừa bằng tổng. Không tối ưu P2 hoặc tính điểm bóng trong thử nghiệm này.
