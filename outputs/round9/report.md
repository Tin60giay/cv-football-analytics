# Vòng 9 · Kiểm tra nối nhầm ID sau GTA-Link

[Ba trận mới](test.csv) · [16 clip cũ](seen.csv) · [Kiểm tra điểm cắt](cuts.csv) · [Khóa thử nghiệm](locked.json) · [Mã](../../experiments/round9)

**Quyết định** Giữ V8 YOLO26m + C+V mặc định. Bản motion giúp giảm 556 lượt lẫn người trên ba clip mới nhưng làm tăng phân mảnh. Chỉ dùng bản tách để rà ID offline. Chưa dùng để tính quãng đường cá nhân.

## Ba trận mới có nhãn

Dùng [SportsMOT validation của MCG-NJU](https://huggingface.co/datasets/MCG-NJU/SportsMOT/tree/main), 25 fps, 1.675 khung, 23.588 lượt nhãn. [Ảnh ba trận theo thứ tự bảng](sources.jpg). Chọn các nguồn khác nhau theo danh sách football và khả năng lấy đủ clip từ kho tar. c601 chỉ tìm được tên thư mục ở đầu kho, thay bằng c004 trước khi chấm. Không điều chỉnh ngưỡng theo điểm ba trận này.

| Trận và clip | Khung | IDF1 C+V → motion | Lượt lẫn người | ID trước → sau |
|---|---:|---:|---:|---:|
| Dortmund – Schalke, c017 | 450 | 63,21 → 65,76% | 291 → 80 | 30 → 43 |
| Bayern – Dortmund, c053 | 550 | 62,35 → 60,83% | 428 → 296 | 40 → 82 |
| NOR – IPS, c004 | 675 | 73,20 → 72,62% | 823 → 610 | 37 → 72 |
| Gộp | 1.675 | 66,74 → 66,62% | 1.542 → 986 | 107 → 197 |

Trung bình đều ba clip tăng 66,25 → 66,40%. IDF1 gộp giảm vì số lượt khớp đúng danh tính giảm 14.255 → 14.230. Số ID chứa nhiều người tăng 51 → 53. Số lần nhãn chuẩn đổi ID dự đoán giữa hai lần ghép liên tiếp tăng 1.181 → 1.184. Đây là chẩn đoán theo ghép từng khung, khác IDSW chính thức. ID trước GTA-Link đạt 59,97% gộp với 782 ID và 119 lượt lẫn người. Tách quá nhiều có thể làm chỉ số lẫn người đẹp hơn dù theo dõi kém liên tục.

Mã video nguồn của cả ba clip nằm ngoài SportsMOT train. [Kiểm tra CRC](overlap.csv) không tìm thấy ảnh trùng nguyên tệp với 11.725 CRC ảnh train V8. [Ảnh đối chiếu SoccerNet](local.jpg) lấy từ 060, 097, 116, 187, 132, 151. Ba trận mới độc lập với việc chọn quy tắc. OSNet từng huấn luyện trên SportsMOT, chưa xác minh hết nguồn dữ liệu của mọi trọng số hoặc loại trừ ảnh mã hóa lại. Đây là mẫu ngắn, không đại diện toàn trận hay điểm chuẩn chính thức.

## Điểm nối

![Ba ví dụ trước và sau điểm nối](examples.jpg)

Mỗi hàng chọn điểm có độ nhảy lớn nhất trong các điểm đã xác minh khác người của từng clip. Trái và phải là hai đầu của một ID gốc. Hai người khác nhau ở hàng đầu từng cùng mang ID 19. Sau sửa người thứ hai mang ID 349.

Cả 90 lần tách đều nằm giữa hai ID BoT-SORT khác nhau được GTA-Link ghép. Ghép được nhãn ở đúng hai đầu trong 15 trường hợp, cả 15 khác người. 75 trường hợp thiếu ít nhất một đầu ghép hợp lệ, có thể gồm cả trọng tài và phát hiện sai. [Kiểm tra phụ](windows.csv) lấy tối đa 12 khung mỗi bên trong ID mới, yêu cầu ít nhất 3 phiếu và 80% đồng thuận, cho 11 điểm khác người và 79 chưa rõ. Hai phép kiểm tra có thể trùng nhau. Không suy ra tỷ lệ đúng 100% cho 90 lần cắt. Tách đúng ở một điểm vẫn có thể làm mất liên kết với cùng người quay lại sau đó.

## Cách làm và đối chứng

Giữ nguyên hộp, vai trò, điểm tin cậy và đội đã bỏ phiếu. Không tính lại đội sau tách. Kiểm tra khoảng trống hoặc thay đổi ID thô trong từng ID GTA-Link. Dùng sparseOptFlow tích lũy đưa chân hộp cũ sang khung mới, chia khoảng cách cho chiều cao lớn hơn giữa hộp cũ đã biến đổi và hộp mới. Với chênh lệch d từ 1 đến 50 khung, tách khi tỷ số vượt 0,65 + 0,245 × d. Không nối lại đoạn rời hoặc xử lý mọi hoán đổi liên tục trong cùng ID thô.

So trên game 9 theo IDF1 trung bình, C+V 81,37%, kiểm tra ngoại hình 80,09%, kết hợp 80,25%, chuyển động 82,00%. Game 8 chỉ để đối chiếu. Trên 16 clip đã xem, IDF1 gộp 78,79 → 79,09%, lượt lẫn người 12.790 → 8.200 trên 140.210 cặp. Số ID tăng 477 → 637. 45/160 điểm tách ghép được nhãn hai đầu, cả 45 khác người.

IDF1 dùng ghép một đối một toàn clip tối đa hóa số khung có IoU ≥ 0,5, chia hai lần số khớp cho tổng nhãn và dự đoán. Riêng kiểm tra lẫn người ghép Hungarian từng khung, ưu tiên số cặp đạt ngưỡng rồi IoU. Với mỗi ID dự đoán, đếm lượt ghép khác nhãn phổ biến nhất. Loại dự đoán trọng tài và dùng cầu thủ cùng thủ môn cho SoccerNet. SportsMOT dùng lớp người ID 1 trong gt.txt, không có tách vai trò tương đương. Cột ids đếm mọi ID đầu ra kể cả trọng tài. Các ID chỉ có nghĩa trong clip.

## Tái lập

Từ gốc project với Python .venv, chạy các tệp trong experiments/round9 theo thứ tự dưới đây. Có thể bỏ qua tải và suy luận khi đã có cache.

~~~text
fetch9.py index
fetch9.py v_2QhNRucNC7E_c017 v_dw7LOz17Omg_c053 v_G-vNjfx1GGc_c004
prepare.py v_2QhNRucNC7E_c017 v_dw7LOz17Omg_c053 v_G-vNjfx1GGc_c004
evaluate9.py
evaluate9.py test
verify9.py overlap
verify9.py
windows.py
examples.py
~~~

Các tệp *_corrected.csv lưu before_id, track_id_raw và track_id mới. Tệp *_links.csv lưu điểm nghi vấn, cờ cut và nhãn chỉ dùng khi chấm. Đã kiểm tra 19 clip không trùng ID trong cùng khung, giữ nguyên mọi cột ngoài ID. Có thể áp dụng riêng bằng apply9.py tracks.csv gmc.npy output.csv với bảng C+V và ma trận GMC cùng độ phân giải. Đã so đầu ra công cụ này với cả ba clip mới.

Tiếp theo nên thử ghép lại hai đoạn cùng người sau khi loại một đoạn chen giữa, có kiểm tra trùng thời gian và đổi cảnh. Ba trận này đã xem, cần nguồn mới khi chấm thay đổi tiếp.
