"""Summarize measured development results; no invented V7 training scores."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT/'src'))
from cvfootball.data import SoccerData,atomic_json
from cvfootball.detection_diagnostics import diagnose_detections
root=PROJECT/'outputs/upstream_upgrade_v7'
val=pd.read_csv(root/'val_comparison.csv');reg=pd.read_csv(root/'regression_comparison.csv')
summary=[]
for split,table in [('validation',val),('known_regression',reg)]:
    for name in ['baseline','moderate']:
        sub=table[table.profile==name]
        summary.append(dict(split=split,profile=name,clips=len(sub),mean_IDF1=float(sub.idf1.mean()),
            IDSW=int(sub.num_switches.sum()),mean_team_accuracy=float(sub.team_accuracy_matched.mean()),
            mean_team_coverage=float(sub.team_known_coverage.mean())))
pd.DataFrame(summary).to_csv(root/'summary.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(13,4))
for ax,key,label,mult in zip(axes,['mean_IDF1','IDSW','mean_team_accuracy'],['Mean IDF1 (%)','ID switches (lower better)','Team accuracy on matched boxes (%)'],[100,1,100]):
    for j,name in enumerate(['baseline','moderate']):
        values=[next(r for r in summary if r['split']==split and r['profile']==name)[key]*mult for split in ['validation','known_regression']]
        ax.bar(np.arange(2)+j*.35,values,.35,label=name)
    ax.set_xticks([.175,1.175],['4 VAL clips','3 seen clips']);ax.set_title(label);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(root/'comparison.png',dpi=150);plt.close(fig)
data=SoccerData(PROJECT.parent)
try:
    raw=[];gt=[]
    for path in sorted((root/'baseline').glob('*_raw.csv')):
        seq=path.name.removesuffix('_raw.csv');p=pd.read_csv(path).assign(seq=seq)
        # Equal temporal sampling from all four baseline clips; not cherry-picked errors.
        frames=set(range(0,750,25));raw.append(p[p.frame.isin(frames)])
        g=data.gt(seq);gt.append(g[g.frame.isin(frames)].assign(seq=seq))
    diagnose_detections(pd.concat(raw,ignore_index=True),pd.concat(gt,ignore_index=True),
        dict(player=.3,goalkeeper=.3,referee=.3,ball=.3),root/'detector_diagnostics',data)
finally:data.close()
selection=json.loads((root/'selection.json').read_text())
ball=pd.read_csv(root/'ball_validation/comparison.csv')
rows=['# V7 — kiểm tra toàn bộ nền tảng và cải tiến có đo lường','',
 'Ngày 14/10/2026. Chưa train detector V7; các số dưới đây là inference/hậu xử lý thực tế với best34 cũ.',
 '', '## Thay đổi đã chạy và đo','',
 '| Phạm vi | Phương án | IDF1 trung bình | Đổi ID | Đúng đội trên box đã match | Có đội |',
 '|---|---|---:|---:|---:|---:|']
for r in summary:
    rows.append(f"| {r['split']} ({r['clips']} clip) | {r['profile']} | {r['mean_IDF1']*100:.2f}% | {r['IDSW']} | {r['mean_team_accuracy']*100:.2f}% | {r['mean_team_coverage']*100:.2f}% |")
rows+=['', 'So sánh dùng **cùng detections**, đủ 750 frame mỗi clip. Sports OSNet chỉ lấy crop người được dự đoán,',
 'không đọc GT khi nối ID/gom đội. Số đội có hoán vị A/B toàn clip khi chấm, tính unknown là sai;',
 'độ chính xác đội chỉ trên box người đã ghép GT, không phải end-to-end accuracy trên mọi GT.',
 'IDF1/IDSW là metric MOT tùy biến player+goalkeeper IoU50, chưa phải leaderboard chính thức.',
 '', 'Chọn moderate bằng 4 clip VAL SNMOT-151/157/163/170, sau đó giữ nguyên cho regression 139/136/145.',
 'Gate: IDF1 trung bình tăng >=1 điểm %, không clip mất >2 điểm, tổng IDSW không tăng, mỗi clip không tăng >1 IDSW,',
 'team accuracy trung bình không giảm >1 điểm. File selection.json lưu cấu hình/nguồn encoder.',
 'Đây là 4/20 clip VAL để phát triển; không gọi là đảm bảo tổng quát. Video nguồn pretrained SportsMOT có thể overlap, chưa xác minh độc lập.',
 '', '![Kết quả thực tế](comparison.png)',
 '', '## Những gì còn thiếu và cách xử lý','',
 '| Mảng | Phát hiện | Đã bổ sung / bước mới | Giới hạn còn lại |',
 '|---|---|---|---|',
 '| Dữ liệu | 39.16% TRAIN và 34.81% VAL ball có cạnh ngắn <8px ở imgsz1280; 1 box player rộng0 | Audit kích thước/nhãn; quarantine box suy biến; crop TRAIN có ngữ cảnh | Duplicate audit chỉ 3 ảnh/clip, chưa exhaustive |',
 '| Bóng | Slicing tăng recall nhưng giảm precision/F1 trên 120 ảnh VAL | Không bật slicing; notebook nhánh ball P2 stride4 riêng, full-frame+crops TRAIN | Chưa train V7, chưa khẳng định AP tăng; thêm model làm chậm inference |',
 '| Player/GK/referee | V6 không cải thiện detector đáng kể, AP GK giảm | Giữ nguyên best34 cho người; chẩn đoán FP/FN từng vai trò, crop lỗi | Chưa có bằng chứng giảm cờ vàng giả trọng tài; cần review FP nền/nhầm role trước sửa nhãn |',
 '| ID | Generic ReID V6 gây nhiều đổi ID hơn | Sports OSNet + offline connector; cấm chung frame/khác scene/khác role | Chưa có splitter sửa một track đã lẫn hai người, ID vẫn đổi nhiều |',
 '| Phân đội | Màu áo lẫn khi overlap/blur, thiếu phiếu đầu track | Gom phiếu áo sạch theo toàn tracklet | Dùng thông tin tương lai; không phải realtime; track lẫn người vẫn có thể gán sai |',
 '| Thủ môn | Vai trò khác đội, màu áo không trùng hai nhóm áo sân | Giữ lớp GK; không ép gán đội theo KMeans áo sân | Cần mapping người dùng hoặc pitch calibration/side validated |',
 '| Đánh giá | Loss/mean mAP che lớp hiếm; lựa chọn tracker V6 chỉ 2 clip đầu300frame | Baseline cùng VAL, AP bóng riêng, F1/precision guard; 4 VAL clip toàn750frame; regression sau chọn | Cần clip mới chưa xem để kiểm định cuối |',
 '| Train/runtime | V6 early-stop sau22epoch, không phải lỗi GPU | 4h tối đa, patience20; DDP/callback/snapshot10epoch; evaluation-only recovery | Chưa test main train/2GPU V7 trên Kaggle; chạy notebook10 smoke trước |',
 '| Camera/sân/thống kê | GMC cho tracker chưa phải tọa độ mét | Ghi rõ chưa calibration, không phát sinh km/h/việt vị/nguy cơ lỗi giả | Cần keypoint sân/homography, camera cut handling và ground truth riêng cho các tính năng này |',
 '', '## Nhánh bóng 4 giờ có gì khác?','',
 '1. Dùng best34 làm trọng số nguồn, giữ detector gốc cho 3 vai trò người. Hệ thống cuối vẫn xuất 4 vai trò.',
 '2. Ball specialist chỉ học 1 class ball, có P2 stride4 bổ sung so với P3 stride8; các head mới chưa được học trước.',
 '3. Crop TRAIN chọn đều thời gian và vị trí bóng ngẫu nhiên trong ngữ cảnh, giữ ảnh full-frame/ảnh không bóng. Không crop VAL/regression.',
 '4. Batch tổng8 trên2GPU, imgsz1280, AdamW lr.001, không mosaic/mixup để tránh co bóng thêm; đây là giả thuyết thử nghiệm, chưa phải tối ưu đã chứng minh.',
 '5. So full-frame VAL ball AP50-95 cũ/mới. Chỉ dùng specialist nếu AP tăng >=0.005, F1 không giảm, precision giảm <=0.03 ở operating point VAL.',
 '6. Nếu specialist thắng, recommended_pipeline.json mô tả hai model; không đổi tên model ball1class thành best4class gây nhầm.',
 '7. Hậu xử lý ID/đội được kiểm tra riêng rồi mới áp dụng video regression. Nếu không đạt gate thì giữ baseline.',
 '', '**Chưa train V7 local.** Đã chạy kiểm tra chuyển nhãn bằng ảnh thật, nạp trọng số P2, forward CUDA và invariant tests.',
 'Máy local chỉ có1GPU nên không thể tuyên bố đã xác nhận train2GPU của V7. Smoke Kaggle là bước kiểm tra trước lượt dài.',
 '', '## Phương án đã thử nhưng loại','',
 '| Phương án | TP/FP/FN | Precision | Recall | F1 |',
 '|---|---:|---:|---:|---:|']
for label,threshold in [('full',.35),('sliced',.30)]:
    sub=ball[(ball.profile==label)&np.isclose(ball.confidence,threshold)]
    if len(sub):
        r=sub.iloc[0];rows.append(f"| {label}, conf{threshold} | {int(r.TP)}/{int(r.FP)}/{int(r.FN)} | {r.precision:.3f} | {r.recall:.3f} | {r.F1:.3f} |")
rows+=['', 'Mẫu này gồm6 frame/clip ×20 clip VAL, IoU50 operating-point metrics, không phải COCO AP hoặc final test.',
 '', 'Ảnh lỗi cho thấy một số FP theo annotation vẫn là người/bóng thật ở biên hoặc bóng phụ ngoài cuộc.',
 'Không được tự đánh nhãn chúng là vật giả: cần thống nhất phạm vi player đang thi đấu / match ball và kiểm tra annotation.',
 'Một model ảnh đơn không luôn phân biệt được bóng đang thi đấu và bóng dự phòng; ROI sân/trajectory/context cần đánh giá riêng.',
 '', '## Repo đã tải và nguồn dùng','',
 '- [Deep-EIoU](https://github.com/hsiangwei0903/Deep-EIoU): OSNet SportsMOT pretrained; kiến trúc Torchreid MIT được chép cùng license.',
 '- [GTA-Link](https://github.com/sjc042/gta-link): connector offline thích nghi độc lập; chưa sao chép toàn bộ splitter/connector chính thức.',
 '- [SoccerNet GameState](https://github.com/SoccerNet/sn-gamestate): đọc team/role tracklet aggregation và hiệu chỉnh sân; không chép nguyên GPL pipeline.',
 '- [GTATrack-STC2025](https://github.com/ron941/GTATrack-STC2025) và [SportsReID](https://github.com/sportsreid/sportsreid): đối chiếu pipeline/nguồn model, chưa thay detector bằng YOLO11x nặng.',
 '- [SAHI](https://github.com/obss/sahi): nguyên lý slicing và cách kiểm tra lỗi; thử tại project chưa đạt gate.',
 '', 'Commit/hash cụ thể ở ../../references/upstream_manifest.json. Không cài nguyên bộ dependency cũ hoặc gọi implementation thích nghi là bản paper đầy đủ.',
 '', '## File xem ngay','',
 '- `videos/SNMOT-139_preview.mp4`, `SNMOT-136_preview.mp4`, `SNMOT-145_preview.mp4`: H264,750frame/30s mỗi video.',
 '- `detector_diagnostics/failure_gallery.png` và `failure_cases.csv`: mẫu120 frame từ4 clip VAL, conf.3 cố định, chưa tune threshold.',
 '- `data_audit/`: thống kê annotation toàn game, ảnh audit và box suy biến.',
 '- Notebook09: 4h main + earlystop + test tự động. Notebook10: chỉ smoke kỹ thuật, không train4h.',
 '- `kaggle/v7/cvfootball_v7_assets.zip`: upload thành Input đi kèm dataset hiện tại.',
 '', 'ID hiển thị chữ trắng trên đầu, không nền/viền; elip chân giữ màu đội. CSV giữ track_id_raw để truy vết từng lần nối.']
(root/'REPORT.md').write_text('\n'.join(rows),encoding='utf-8')
print(pd.DataFrame(summary).to_string(index=False));print(root/'REPORT.md')
