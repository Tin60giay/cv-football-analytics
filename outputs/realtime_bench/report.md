# Benchmark Realtime & Near-Realtime · CV Football

Đo thực tế trên GPU local **NVIDIA GeForce RTX 4060 Laptop GPU**, FP16, khung hình nguồn `1920×1080` (`SNMOT-151`, 20 khung warm-up + 150 khung đo sống = 6 giây ở 25 FPS). Một detector 4 lớp duy nhất bắt đồng thời người và bóng; không chạy song song Boxer.

## 1. Tốc độ & độ trễ từng công đoạn (ngưỡng 25 FPS = 40,0 ms/khung)

| Cấu hình | imgsz | ReID | NBJW stride | Decode (ms) | YOLO (ms) | GMC (ms) | ReID+áo (ms) | Track+đội (ms) | NBJW (ms) | Compute FPS | E2E FPS | p95 E2E (ms) | Đạt 25 FPS? |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `V8_Online_Full` | 1280 | Có | 5 | 9.2 | 45.0 | 19.1 | 50.9 | 2.5 | 41.7 | **6.3** | **5.9** | 343.5 | ❌ |
| `V8_Online_NoReID` | 1280 | Không | 10 | 9.1 | 45.2 | 18.3 | 4.7 | 1.8 | 20.6 | **11.0** | **10.0** | 282.8 | ❌ |
| `V7_Online_ReID` | 1280 | Có | 5 | 8.4 | 26.2 | 17.8 | 48.1 | 2.4 | 41.2 | **7.4** | **6.9** | 317.9 | ❌ |
| `V7_Online_Fast960` | 960 | Không | 10 | 8.7 | 22.3 | 17.9 | 4.5 | 1.8 | 20.7 | **14.9** | **13.2** | 257.1 | ❌ |

## 2. Độ chính xác theo độ trễ: Online 0s vs Near-Realtime ≤ 2,0s vs Offline 30s (7 clip)

| Detector | Chế độ | Lookahead tối đa | IDF1 G9 | IDF1 G8 | MOTA G9 | MOTA G8 | IDSW G9 | IDSW G8 | Đúng đội G9 | Đúng đội G8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V8 · YOLO26m | `Online_0s_NoReID` | 0.0 s | 64.78% | 68.81% | 91.28% | 86.29% | 135 | 146 | 93.31% | 87.85% |
| V8 · YOLO26m | `Online_0s_ReID` | 0.0 s | 66.50% | 72.34% | 91.06% | 85.94% | 195 | 155 | 93.71% | 89.92% |
| V8 · YOLO26m | `NearRT_2s_Window` | 2.0 s | 64.28% | 78.73% | 90.78% | 85.62% | 299 | 231 | 98.28% | 96.85% |
| V8 · YOLO26m | `Offline_30s_CV` | 30.0 s | 81.37% | 77.86% | 91.12% | 85.99% | 174 | 144 | 99.56% | 94.99% |
| V7 · YOLO11s | `Online_0s_NoReID` | 0.0 s | 60.97% | 63.19% | 89.21% | 81.63% | 196 | 247 | 93.14% | 87.02% |
| V7 · YOLO11s | `Online_0s_ReID` | 0.0 s | 64.44% | 68.14% | 88.90% | 80.90% | 196 | 251 | 93.73% | 89.26% |
| V7 · YOLO11s | `NearRT_2s_Window` | 2.0 s | 64.75% | 72.51% | 88.55% | 80.58% | 331 | 343 | 98.50% | 95.68% |
| V7 · YOLO11s | `Offline_30s_CV` | 30.0 s | 75.70% | 73.75% | 88.93% | 80.96% | 184 | 238 | 96.38% | 97.49% |

## 3. Homography theo chế độ thời gian (5.250 khung / 7 clip)

| Chế độ | Lookahead tối đa | Khung hợp lệ / 5.250 | Độ phủ | Lệch trung vị so Offline (m) | p95 lệch (m) |
|---|---:|---:|---:|---:|---:|
| `Online_0s` | 0.0 s | 4863 | 92.63% | 0.294 | 1.031 |
| `NearRT_2s` | 1.0 s | 4754 | 90.55% | 0.000 | 0.000 |
| `Offline_30s` | 30.0 s | 4754 | 90.55% | 0.000 | 0.000 |

## 4. Kết luận & giới hạn

- Phép đo FPS thực hiện trên **1 máy laptop GPU duy nhất** với PyTorch/Ultralytics eager FP16 (chưa xuất TensorRT / ONNX / multi-stream).
- Số liệu trên 7 clip đã xem (`G9`, `G8`) phục vụ đánh giá nội bộ về sự đánh đổi giữa độ trễ và độ chính xác. **Giữ mặc định offline `V8 + C+V`** theo quyết định dự án.
- Chế độ `NearRT_2s_Window` dùng cửa sổ trượt với độ trễ nhìn trước tối đa đúng `50` khung (`2,0 s` ở 25 FPS), nối lại ID qua vùng chồng lấp lịch sử.
