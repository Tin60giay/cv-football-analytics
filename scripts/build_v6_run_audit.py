"""Build a factual audit and a no-training baseline recovery notebook from saved run evidence."""
from pathlib import Path
import base64
import json
import re
import textwrap
import ast

PROJECT=Path(__file__).resolve().parents[1]
AUDIT=PROJECT/'outputs/v6_run_audit_20261014'
source=Path('downloads/fuutbul-v3.ipynb')
nb=json.loads(source.read_text(encoding='utf-8'))
curves=next(c for c in nb['cells'] if c.get('id')=='review-curves')
for item in curves.get('outputs',[]):
    encoded=item.get('data',{}).get('image/png')
    if encoded:
        if isinstance(encoded,list):encoded=''.join(encoded)
        (AUDIT/'saved_convergence.png').write_bytes(base64.b64decode(encoded));break

report='''# Kiểm tra lượt Futbul V3 / notebook V6

Nguồn: notebook fuutbul-v3.ipynb người dùng cung cấp, có output đã thực thi.
Cell code trùng hoàn toàn với bản V6 đã giao; không phải người dùng sửa nhầm cấu hình.

## Vì sao chưa đủ một giờ đã dừng

- Main train chạy **22 epoch, 41.99 phút**, batch tổng 24, trên hai GPU T4.
- `TRAIN_HOURS=4.0` là trần thời gian, không phải số giờ bắt buộc.
- Early stopping patience 20 tìm best epoch **2**, sau đó không cải thiện 20 epoch.
- Log có `EarlyStopping`, summary `reason=early_stopping`, `stopped_by_user=false`.
- Không có traceback/OOM/quota failure trong cell train. Evaluation và xuất video đã hoàn tất.
- Epoch cuối mAP50-95 0.45547, so với best training 0.48347: giảm **2.80 điểm phần trăm**.

## Fine-tune có cải thiện detector không

So lại trên cùng 1000 ảnh validation, cùng imgsz 1280:

| Chỉ số | Model gốc epoch 34 | Best fine-tune | Chênh lệch điểm % |
|---|---:|---:|---:|
| mAP50-95 | 48.3842% | 48.4553% | +0.0711 |
| mAP50 | 81.6587% | 81.2498% | -0.4089 |
| AP50-95 player | 61.8436% | 62.3334% | +0.4899 |
| AP50-95 goalkeeper | 58.3808% | 57.2433% | -1.1376 |
| AP50-95 referee | 56.6013% | 57.0121% | +0.4108 |
| AP50-95 ball | 16.7111% | 17.2325% | +0.5214 |

Đây không phải cải thiện rõ. Ngưỡng khuyến nghị cần macro tăng >0.1 điểm % và không lớp nào
giảm AP >1 điểm %. Cả hai điều kiện đều không đạt; notebook đã chọn **original_best**.
Hash của `recommended.pt` đúng y hệt best.pt gốc:
`7e59027f3cc1e270292fb12bfb52a6879331dc35eb50dbf583f73a4e4280703e`.

Video cuối dùng model **gốc**, không dùng detector fine-tune kém dần ở epoch cuối.
Người dùng tải `train/weights/best.pt` hoặc `best_final.pt` sẽ lấy model fine-tune;
`snapshots/recommended.pt` mới là model được chọn cho video của lượt này.

Train loss giảm, validation loss tăng và validation mAP giảm là dấu hiệu phù hợp với
overfit/không còn tiến bộ trên split này. Không chứng minh được riêng việc tắt mosaic,
LR hay hard-frame sampling gây lỗi, vì V6 thay nhiều yếu tố cùng lúc.

## Vì sao video tracking tệ hơn

Notebook bật ReID sau khi chọn từ hai clip VAL SNMOT-151/152, mỗi clip 300 frame.
Ở đó mean IDF1 tăng 84.49% → 88.74%, IDSW giảm 33 → 25. Phép chọn này quá hẹp;
kết quả không chuyển tốt sang ba clip regression có áo, cầu thủ và che khuất khác.

Cùng detector gốc và cùng detection trong lượt Kaggle vừa chạy:

| Clip | IDF1 không ReID | IDF1 có ReID | IDSW không ReID | IDSW có ReID |
|---|---:|---:|---:|---:|
| SNMOT-139 | 59.08% | 60.29% | 73 | 83 |
| SNMOT-136 | 69.41% | 69.39% | 51 | 53 |
| SNMOT-145 | 58.43% | 58.47% | 102 | 108 |
| Tổng IDSW | | | **226** | **244** |

ID switch tăng **18 / 226 = 7.96%**. IDF1 tăng ở một clip không đồng nghĩa ít nhảy ID hơn.
ReID còn tăng thời gian tracking/render khoảng 3.7–4.5 lần ở các clip này.
Đây là lỗi tổng quát hóa của chính sách chọn tracker, không phải bằng chứng detector gốc bị thay xấu.

## Điều chỉnh trước mắt

1. Giữ checkpoint gốc / recommended.pt. Không kéo dài fine-tune hiện tại bằng tắt patience.
2. Xem bản đã render **không ReID** trong `evaluation/tracker_baseline/` của cùng lượt.
3. Notebook 08 chỉ đọc kết quả đã có và tạo H.264 riêng từ các video baseline ấy, không gọi YOLO/train.
   Không thay model, không sửa config hay ghi đè video ReID; không cần GPU.
4. Trước lượt train tiếp, cần ablation có kiểm soát: lần lượt LR, sampling, augmentation,
   và nhiều clip VAL có che khuất. Các clip regression đã xem không trở thành final test.
5. ReID generic chưa đủ phân biệt danh tính cầu thủ mặc áo giống nhau. Muốn xử lý căn bản
   cần thử encoder theo danh tính/tracklet thể thao và nối tracklet offline có ràng buộc,
   đo IDF1 + IDSW + recall, trước khi tích hợp mặc định.

Tôi chịu trách nhiệm về cấu hình V6 và phép chọn tracker trên hai clip quá hẹp.
Các kiểm tra kỹ thuật trước khi giao xác nhận code chạy được, không xác nhận chất lượng fine-tune.
Lượt thực tế này đã cho thấy thay đổi chưa đạt mục tiêu cải thiện.
'''
(AUDIT/'REPORT.md').write_text(report,encoding='utf-8')

cells=[]
def md(identity,body):cells.append(dict(cell_type='markdown',id=identity,metadata={},source=textwrap.dedent(body).strip().splitlines(keepends=True)))
def code(identity,body):
    body=textwrap.dedent(body).strip()+'\n';ast.parse(body)
    cells.append(dict(cell_type='code',id=identity,metadata={},source=body.splitlines(keepends=True),outputs=[],execution_count=None))

md('purpose','''
# Xem và khôi phục video baseline từ lượt V6 — không train lại, không cần GPU

Lượt V6 đã dừng bình thường ở epoch 22 sau ~42 phút vì patience 20.
Recommended detector là model gốc. ReID được chọn trên hai clip VAL nhưng làm tăng
IDSW 226 → 244 ở ba clip regression. Notebook này dùng **video không ReID đã có**
để tạo bản H.264 riêng. Không gọi detector/tracker, không đổi config/checkpoint hay ghi đè video cũ.

Nếu runtime cũ còn tồn tại, cứ chạy. Nếu Kaggle đã xóa runtime, gắn `cvfootball_v6_results.zip`
hoặc thư mục kết quả đã giải nén làm Input; notebook tìm dữ liệu từ đó.
Có thể chọn Accelerator None để không dùng quota GPU. Nguồn thiếu thì dừng, không tự train.
''')
code('paths','''
import json,sys,subprocess,shutil,zipfile,hashlib,csv
from pathlib import Path
RUN_FOLDER=""  # Tùy chọn: đường dẫn thư mục run đã khôi phục/upload vào Input.
OLD_ROOT=Path('/kaggle/working/cvfootball_gpt_v6')
OUT=Path('/kaggle/working/v6_baseline_review');OUT.mkdir(parents=True,exist_ok=True)
CLIPS=['SNMOT-139','SNMOT-136','SNMOT-145']
EMBED_VIDEO=False  # True: embed video into notebook JSON, which makes saved notebooks very large.
candidates=[Path(RUN_FOLDER)] if RUN_FOLDER else [OLD_ROOT/'project_GPT/runs/finetune_best34_4h_2gpu_v6']
if not RUN_FOLDER:
    candidates += [p.parent for p in Path('/kaggle/input').rglob('checkpoint_recommendation.json')]
    candidates += [p.parent for p in Path('/kaggle/input').rglob('training_summary.json')]
matches=[p for p in candidates if (p/'evaluation/tracker_baseline').is_dir()]
if not matches and not RUN_FOLDER:
    for path in Path('/kaggle/input').rglob('cvfootball_v6_results.zip'):
        # Read a fixed set of entries into a fixed output directory; do not extract arbitrary paths.
        restored=OUT/'source_run';wanted=[]
        for clip in CLIPS:
            wanted += [f'evaluation/tracker_baseline/{clip}_{s}' for s in
                       ['ellipse.mp4','people.csv','ball_trajectory.csv','raw.csv']]
        wanted += ['evaluation/tracking_comparison.csv','checkpoint_recommendation.json','training_summary.json',
                   'tracker_selection.json','config.json']
        with zipfile.ZipFile(path) as archive:
            names=set(archive.namelist())
            if not all('run/evaluation/tracker_baseline/'+c+'_ellipse.mp4' in names for c in CLIPS):continue
            for relative in wanted:
                name='run/'+relative
                if name not in names:continue
                target=restored/relative;target.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(name) as source,target.open('wb') as output:shutil.copyfileobj(source,output)
        matches=[restored];break
if not matches:raise FileNotFoundError('Không còn video baseline V6. Gắn bundle cvfootball_v6_results.zip hoặc đặt RUN_FOLDER; không train lại.')
SOURCE=matches[0];BASELINE=SOURCE/'evaluation/tracker_baseline'
recommendation_path=SOURCE/'checkpoint_recommendation.json'
recommendation=json.loads(recommendation_path.read_text()) if recommendation_path.exists() else {}
for clip in CLIPS:
    assert (BASELINE/f'{clip}_ellipse.mp4').is_file(),f'Thiếu video {clip}'
    assert (BASELINE/f'{clip}_people.csv').is_file(),f'Thiếu CSV đánh dấu hoàn tất {clip}'
print('Đọc kết quả từ:',SOURCE)
print('Xuất bản xem riêng:',OUT)
''')
md('explain-metrics','''
## Đối chiếu lượt cũ

Đọc các file đã lưu. Hai nhóm tracking dùng cùng detection: baseline và ReID được chọn trên VAL.
Không dùng bảng này để gọi ba clip là test độc lập hoặc chứng minh một tracker tốt ở mọi trận.
''')
code('metrics','''
from IPython.display import display,Markdown,FileLink,Video
for name in ['training_summary.json','checkpoint_recommendation.json','tracker_selection.json']:
    path=SOURCE/name
    if path.exists():display(Markdown('**'+name+'**'));print(path.read_text())
comparison=SOURCE/'evaluation/tracking_comparison.csv'
if comparison.exists():
    with comparison.open() as stream:rows=list(csv.DictReader(stream))
    for row in rows:
        print(row['seq'],row.get('variant'),
              'IDF1',round(float(row['idf1'])*100,2),'IDSW',row['num_switches'])
''')
md('explain-convert','''
## Tạo video H.264 từ bản baseline đã render

Chỉ đổi codec để mở được trong browser. Không thay số ID hoặc màu đội bằng cách đánh số lại.
Nếu `imageio_ffmpeg` chưa có, chỉ cài gói ffmpeg này vào thư mục riêng; không thay Torch/NumPy/OpenCV.
Mỗi clip dự kiến 750 frame, 25 FPS = 30 giây. Lưu nguồn và hash CSV để kiểm tra.
''')
code('convert','''
try:import imageio_ffmpeg
except ImportError:
    deps=OUT/'ffmpeg_dependency'
    subprocess.run([sys.executable,'-m','pip','install','--target',str(deps),'--no-deps',
                    'imageio-ffmpeg==0.6.0'],check=True)
    sys.path.insert(0,str(deps));import imageio_ffmpeg
records=[]
for clip in CLIPS:
    source=BASELINE/f'{clip}_ellipse.mp4';target=OUT/f'{clip}_no_reid_preview.mp4'
    staged=OUT/f'{clip}_no_reid_preview.part.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-i',str(source),
        '-c:v','libx264','-preset','veryfast','-crf','22','-threads','4','-pix_fmt','yuv420p',
        '-an','-movflags','+faststart',str(staged)],check=True)
    staged.replace(target)
    # ffmpeg null decode checks the entire video, without an OpenCV dependency.
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(target),'-f','null','-'],check=True)
    for suffix in ['people.csv','ball_trajectory.csv','raw.csv']:
        original=BASELINE/f'{clip}_{suffix}'
        if original.exists():shutil.copy2(original,OUT/original.name)
    csv_path=BASELINE/f'{clip}_people.csv'
    records.append(dict(clip=clip,source=str(source),path=str(target),tracker='BoT-SORT without ReID',
        people_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),detector=recommendation.get('recommended_source','unknown'),
        trained=False,inference_rerun=False,decode_verified=True))
    print('Đã tạo:',target)
    display(FileLink(str(target)))
    if EMBED_VIDEO:display(Video(filename=str(target),embed=True,width=960))
(OUT/'provenance.json').write_text(json.dumps(records,indent=2))
''')
md('finish','''
Model nên giữ lúc này là `snapshots/recommended.pt`, hash giống best epoch 34.
Không cần chạy lại cell train để xem bản không ReID. Video ReID cũ vẫn nằm nguyên trong thư mục cũ.
Nếu đọc lỗi trên hai bộ video, ưu tiên so cùng clip/thời điểm; mAP detector không đo giữ ID.
''')
result=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'name':'python3','display_name':'Python 3'},
    'language_info':{'name':'python'},'kaggle':{'isGpuEnabled':False,'isInternetEnabled':True,'language':'python'}},cells=cells)
target=PROJECT/'notebooks/08_v6_review_restore_baseline_no_train.ipynb'
target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('Audit:',AUDIT/'REPORT.md')
print('Recovery notebook:',target)
