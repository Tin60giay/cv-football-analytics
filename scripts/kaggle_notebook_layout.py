"""Build the teaching notebook; keep the one-cell export as an optional fallback."""
import ast
import textwrap


def build_cells(template, modules):
    cells=[]

    def markdown(identity, text):
        cells.append(dict(cell_type='markdown',id=identity,metadata={},
                          source=textwrap.dedent(text).strip().splitlines(keepends=True)))

    def code(identity, source):
        if source.startswith('%%writefile '):
            # Cell magic keeps Python highlighting; its body is the exact module source.
            ast.parse(source.partition('\n')[2],filename=identity)
            if not source.endswith('\n'):source+='\n'
        else:
            source=textwrap.dedent(source).strip()+'\n'
            ast.parse(source,filename=identity)
        cells.append(dict(cell_type='code',id=identity,metadata={},source=source.splitlines(keepends=True),
                          outputs=[],execution_count=None))

    markdown('overview', '''
    # CV Football V4: train 2 GPU T4 và kiểm tra pipeline 4 lớp trên Kaggle

    **Bản V4:** train DDP trên GPU 0 và 1, batch tổng 16 (=8/GPU), workers 2/GPU.
    Torchrun chạy file Python trực tiếp để giữ callback; chỉ rank 0 ghi dashboard/snapshot.
    Test/render chạy một lần trên GPU 0 sau khi cả hai tiến trình train kết thúc.
    VRAM cấp theo nhu cầu, không cần dùng hết 16 GB. Smoke kiểm tra cả hai GPU;
    thiếu bộ nhớ sẽ giảm batch, không âm thầm chuyển về một GPU.

    OpenCV 4.11.0.86 tương thích Ultralytics 8.4.174; kiểm tra toàn bộ
    đồ thị phụ thuộc trước cài; Python 3.13/3.14 dùng NumPy 2; tạo venv không gọi ensurepip.

    Notebook đi theo thứ tự **cấu hình → kiểm tra Input → cài môi trường → tạo module →
    xem dữ liệu thật → train → tự test/render → đọc kết quả**. Chạy lần lượt từ trên xuống.
    Những cell tạo module là mã hỗ trợ đã đóng gói để notebook chạy độc lập; bạn có thể đọc
    nhưng chưa cần sửa khi chạy thử lần đầu. Phần bạn thường chỉnh là **bước 1**.

    Detector YOLO11s học `player`, `goalkeeper`, `referee`, `ball`. BoT-SORT ghép ID chung
    cho người, rồi biểu quyết vai trò theo track. K-Means + phiếu màu áo theo thời gian
    phân đội cầu thủ sân; thủ môn giữ vai trò riêng và hiện chưa được gán đội A/B.
    Elip dưới chân chỉ thay cách trình bày; box vẫn dùng để tính toán.

    **Trước khi chạy:** chọn **GPU T4 x2** và bật Internet trong Settings; đợi dataset Input tải xong.
    Không chạy draft và Save & Run All đồng thời. Giữ tab/máy bật nếu muốn thử tải model
    về trình duyệt mỗi 10 epoch; browser/Kaggle có thể chặn tải tự động, Output vẫn giữ file.
    Nếu dùng Save & Run All, có thể rời máy nhưng không trông chờ tải về browser lúc đó.

    Lượt main train giới hạn khoảng **4 giờ**, có **patience 20 epoch**. Cài đặt, chuẩn bị,
    smoke và test/render nằm ngoài ngân sách này. Cell train tự làm test ngay khi kết thúc,
    kể cả kết thúc sớm; không cần Codex hoạt động để điều khiển lượt chạy.
    ''')
    config=template[template.index('TRAIN_ROOT ='):template.index('import json, os')]
    markdown('explain-config', '''
    ## 1. Cấu hình lượt thử

    **Mục đích:** tập trung các lựa chọn cần sửa tại một chỗ. **Đầu vào:** hai đường dẫn
    Input bạn cung cấp. **Đầu ra:** biến cấu hình dùng ở các cell sau, chưa train gì.

    `IMGSZ=1280` giữ chi tiết bóng nhỏ nhưng tốn VRAM. `TRAIN_DEVICES=[0,1]` dùng hai GPU.
    `BATCH=16` là tổng cả hai GPU (=8 ảnh/GPU); `WORKERS=2` là số worker đọc ảnh mỗi GPU.
    Smoke thử đúng batch/imgsz của main, có giảm batch khi OOM. Đây là mức khởi đầu,
    chưa phải batch tối ưu đã đo trên Kaggle. `EVAL_BATCH=4` dành cho test/render trên GPU 0.
    `TRAIN_STEP=10` lấy 1/10 frame để bớt ảnh liền nhau giống nhau; Input nguồn vẫn giữ nguyên.
    Train game 4/6, val game 9; game 8 là **regression đã dùng trước đây**, chưa phải final test độc lập.
    Không tự đổi game nếu dữ liệu thiếu. Khi đổi model, split hay hyperparameter, đổi `RUN_ID`
    để tránh dùng lại checkpoint của thí nghiệm khác. Không cần đổi chỉ vì chạy tiếp cùng cấu hình.

    `EARLY_STOP_PATIENCE=20` nghĩa là 20 epoch không cải thiện **validation mAP50-95**,
    không phải 20 epoch có loss dao động. `PREVIEW_FRAMES` là chỉ số từ 0.
    ''')
    code('config',config)
    markdown('explain-paths', '''
    ## 2. Kiểm tra đường dẫn và tạo thư mục kết quả

    **Mục đích:** dừng sớm nếu chưa có Input/Python phù hợp hoặc có worker đang chạy cùng lượt.
    **Đầu ra:** `ROOT` chứa dữ liệu đã chuẩn bị/kết quả; `RUNTIME` chứa môi trường và mã hỗ trợ.
    Cell này kiểm tra thư mục tồn tại; bước 9 mới kiểm tra game ID, ảnh và nhãn cụ thể.
    ''')
    code('paths',template[template.index('import json, os'):template.index('# 2) RUNTIME')])
    markdown('explain-install', '''
    ## 3. Cài môi trường riêng cho worker

    **Mục đích:** kế thừa Torch/CUDA của Kaggle và cài các phiên bản thư viện đã chọn trong
    venv riêng, tránh thay thư viện đang được kernel notebook sử dụng. **Đầu ra:** `PYTHON`
    trỏ tới Python chạy train/test. Cần Internet; lần đầu cell này có thể mất vài phút.

    Ultralytics chạy YOLO/BoT-SORT; OpenCV đọc/vẽ video; scikit-learn chạy K-Means;
    motmetrics tính IDF1/IDSW/MOTA; matplotlib vẽ biểu đồ. Python 3.13/3.14 dùng NumPy 2
    và wheel mới; Python 3.11/3.12 giữ bộ NumPy 1.26. Hàm khoảng cách IoU của pipeline
    đã tương thích NumPy 2 mà giữ cách tính metric. Cell kiểm tra import/ABI/metric trước train;
    Torch/Torchvision CUDA có sẵn được giữ nguyên bằng constraints.
    Chỉ cài một flavor OpenCV. Ultralytics 8.4.174 loại trừ OpenCV 4.13.0.90, nên bản này
    dùng 4.11.0.86. `pip --dry-run` xét toàn bộ phụ thuộc cùng Torch/Torchvision thực tế;
    kế hoạch ghi trong `dependency_plan.json`, rồi mới cài và chạy kiểm tra import/ABI.
    Venv được tạo với `--without-pip` để không gọi ensurepip của hệ điều hành. Nếu pip
    chưa có trong worker, pip của kernel cài nó vào đúng venv qua `--python`.
    Thư mục theo phiên bản Python tránh dùng lại venv cũ đã lỗi. Log bootstrap lưu trong
    `cvfootball_runtime/runtime_bootstrap.log`; không xóa dataset/checkpoint khi sửa môi trường.
    ''')
    code('install',template[template.index('# INSTALL_RUNTIME_START'):template.index('# 3) MÃ NGUỒN')])
    markdown('explain-module-writer', '''
    ## 4. Chuẩn bị cách ghi module

    **Mục đích:** các cell 5–7 ghi mã nguồn đọc được ra runtime; không cần upload cả project.
    Hàm dưới tạo package và ghi YAML. Các cell module dùng `%%writefile`: dòng đầu yêu cầu
    Jupyter ghi toàn bộ Python phía dưới thành file `.py`, không bọc code trong chuỗi ký tự.
    Vì vậy code có màu cú pháp Python bình thường và có thể sửa trực tiếp từng dòng.
    Ở giai đoạn này chỉ **ghi file**, chưa chạy train hay đánh giá.
    ''')
    code('module-writer', '''
    import ast
    FILE_SOURCES = {}  # Giữ source để kiểm tra/đóng gói; không dùng payload nén.

    def write_module(name, source):
        if name.endswith('.py'):
            ast.parse(source, filename=name)
        path = RUNTIME / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding='utf-8')
        FILE_SOURCES[name] = source
        print('Đã ghi:', path)

    write_module('cvfootball/__init__.py', '')
    ''')

    descriptions=[
        ('data', '5a. Đọc SoccerNet và chuyển nhãn sang YOLO', 'cvfootball/data.py', '''
        **Đầu vào:** seqinfo.ini, gameinfo.ini, gt/gt.txt và ảnh img1 từ Input.
        **Đầu ra khi được gọi:** data.yaml, ảnh/label theo train/val/regression và manifest số lượng.
        Giữ 4 lớp; vẫn giữ frame không có box. Chia theo trận thay vì chia ngẫu nhiên frame
        gần nhau để hạn chế rò rỉ dữ liệu. Hash metadata giúp phát hiện Input thay đổi khi resume;
        đây không phải hash toàn bộ pixel ảnh. Ảnh được symlink tới Input để tiết kiệm dung lượng.
        '''),
        ('pipeline', '5b. Detection, tracking, phân đội và vẽ video', 'cvfootball/pipeline.py', '''
        **Đầu vào khi chạy test:** detection YOLO từng frame và ảnh gốc; GT chỉ phục vụ đánh giá.
        **Đầu ra:** MP4 elip/ID, CSV track/role/team/ball và metric detection/tracking/phân đội.

        BoT-SORT dùng ghép chuyển động và GMC cho camera; ReID hiện tắt. K-Means dùng crop thân
        áo sạch, loại cỏ/nhòe/che khuất rồi tích lũy phiếu theo track; crop không đủ chắc chắn
        trả về team=-1. Thủ môn/trọng tài không đưa vào cụm áo cầu thủ sân. Bóng mất detection
        chỉ được dự đoán tối đa 5 frame, có nhãn observed/predicted/missing tách biệt.
        Pipeline hiện xử lý video offline hai lượt, chưa có tọa độ mét/tốc độ thật/việt vị.
        Che khuất lâu vẫn có thể đổi ID; cần xem metric và các đoạn va chạm để kết luận.
        '''),
        ('monitoring', '6a. Theo dõi train, biểu đồ và checkpoint', 'cvfootball/monitoring.py', '''
        **Đầu vào:** callback thật từ trainer và results.csv. **Đầu ra:** progress event,
        ảnh raw/GT/prediction, convergence.png, chẩn đoán và snapshot model.

        Loss box đo lỗi định vị, cls đo phân lớp, DFL hỗ trợ hồi quy box. mAP50-95 đo detector
        trên nhiều ngưỡng IoU, không đo giữ ID hay đúng đội. AP riêng từng lớp giúp thấy bóng/thủ
        môn yếu dù player tốt. Mỗi 10 epoch copy **best đã tìm được tới lúc đó** và bỏ optimizer
        ở bản copy để tải nhẹ; last.pt gốc vẫn giữ để resume. Kết thúc luôn tạo best_final.pt.
        Chẩn đoán chững/overfit cần ít nhất 20 epoch và chỉ là heuristic, không chứng minh hội tụ.
        '''),
        ('experiment', '6b. Điều phối smoke, train và đánh giá', 'cvfootball/experiment.py', '''
        **Đầu vào:** config, dataset và pretrained YOLO11s COCO. **Đầu ra:** trạng thái chạy,
        checkpoint, lịch sử train, ngưỡng chọn trên val, báo cáo và video regression.

        Smoke chạy nhỏ để kiểm tra kỹ thuật trước lượt main; điểm smoke không đại diện chất lượng.
        Main train tối đa khoảng 4 giờ với patience 20; mosaic dự kiến tắt trong 30 phút cuối.
        Nếu early stop tới sớm, phase sạch đó có thể chưa diễn ra. Checkpoint/ngưỡng dùng val;
        regression không dùng để chọn model. Sau khi train dừng bình thường, best.pt tự đi vào test.
        '''),
        ('distributed', '6c. Train song song trên hai GPU', 'cvfootball/distributed.py', '''
        **Mục đích:** khởi chạy hai rank bằng torchrun, mỗi rank gắn một GPU.
        DDP chia batch tổng, đồng bộ gradient để train một model; không gộp VRAM thành 32 GB.
        Rank 0 ghi checkpoint/chart/download và hạn giờ; cả hai rank đồng bộ thời điểm tắt mosaic,
        scheduler và dừng train. Mỗi GPU báo VRAM riêng; GPU reserved là bộ nhớ, không phải % compute.
        OOM giảm batch tổng 16 → 8 → 4; có checkpoint thì resume, giữ hạn giờ 4 giờ.
        Parent đợi hai rank kết thúc rồi test/render một lần. Log: smoke_ddp.log và train_ddp.log.
        '''),
        ('ui', '7a. Hiển thị dashboard và yêu cầu browser tải model', 'notebook_ui.py', '''
        **Đầu vào:** event JSON từ worker. **Đầu ra:** dashboard cập nhật tại chỗ, ảnh/chart và link tải.
        Worker dùng venv riêng; kernel này chỉ đọc event/hiển thị để tránh xung đột thư viện.
        Tải tự động dùng JavaScript, kiểm tra size/SHA256 trước khi yêu cầu browser tải. Kaggle
        có thể chặn script/endpoint hoặc browser chặn nhiều download: file trong Output là bản lưu
        chắc chắn; chưa kiểm thử tải tự động trong tài khoản của bạn. Không coi hiện link là đã tải xong.
        '''),
        ('runner', '7b. Worker, khôi phục lỗi và xuất kết quả', 'runner.py', '''
        **Đầu vào:** config JSON và chế độ prepare/full. **Đầu ra:** log/event, kết quả đã đóng gói.
        Prepare chỉ kiểm tra GPU/dữ liệu, tạo dataset và preview. Full chạy smoke → train → test.
        Lỗi bộ nhớ có checkpoint được thử lại tối đa hai lần với batch=2/workers=0 và ngân sách
        còn lại; không tự bắt đầu lại từ COCO. Khi runtime Kaggle bị xóa, cần khôi phục checkpoint
        đã lưu để resume. Worker này chạy trên Kaggle, không chạy GPU ở máy Windows của bạn.
        ''')]
    for identity,title,name,description in descriptions:
        markdown('explain-'+identity,'## '+title+'\n\n'+textwrap.dedent(description).strip()+
                 '\n\nCell dưới **ghi module hỗ trợ**, chưa thực thi pipeline. Mã nguồn đầy đủ để bạn tra cứu từng hàm.')
        code('module-'+identity,'%%writefile /kaggle/working/cvfootball_runtime/'+name+'\n'+modules[name])
    markdown('explain-runtime-config', '''
    ## 8a. Lưu cấu hình và tham số tracker

    **Mục đích:** ghi config JSON và YAML để các tiến trình dùng đúng cùng cấu hình.
    **Đầu ra:** config_kaggle.json, input_paths.json và botsort_local.yaml.
    Các ngưỡng high/low và track_buffer trong YAML điều khiển ghép track; confidence detector
    thấp giữ ứng viên cho tracker nhưng vẫn có thể tăng false positive. Đây là baseline để đo.
    ''')
    tracker=repr(modules['botsort_local.yaml'])
    part=template[template.index('config=dict('):template.index('# 5) HIỂN THỊ')]
    checks='''
    # Kiểm tra cú pháp những module vừa ghi bằng %%writefile, trước khi khởi động worker.
    for module_name in ('cvfootball/data.py', 'cvfootball/pipeline.py', 'cvfootball/monitoring.py',
                        'cvfootball/experiment.py', 'cvfootball/distributed.py', 'notebook_ui.py', 'runner.py'):
        module_path = RUNTIME / module_name
        ast.parse(module_path.read_text(encoding='utf-8'), filename=str(module_path))
    print('Cú pháp các module: OK')
    '''
    code('runtime-config',textwrap.dedent(checks).strip()+"\n# YAML tracker cũng được đóng gói, không tải từ project local.\nwrite_module('botsort_local.yaml', "+tracker+")\n"+part)
    markdown('explain-worker-helper', '''
    ## 8b. Kết nối worker với notebook

    **Mục đích:** định nghĩa run_worker(mode) để chạy bằng venv, ghi đủ log và đưa event thật
    lên màn hình. **Đầu ra:** hàm hỗ trợ, chưa khởi động train. Nếu ngắt cell đang chạy, worker
    sẽ bị dừng và checkpoint của epoch hoàn tất gần nhất còn trong Output.
    ''')
    code('worker-helper', '''
    sys.path.insert(0, str(RUNTIME))
    import importlib, notebook_ui
    importlib.reload(notebook_ui)  # Nhận UI mới cả khi kernel từng nạp bản cũ.
    from notebook_ui import NotebookUI

    def run_worker(mode):
        # Mỗi lần chạy là một process mới, nên module vừa ghi được nạp đúng từ đĩa.
        ui = NotebookUI(ROOT, auto_download=AUTO_BROWSER_DOWNLOAD)
        state_path = run / 'status.json'
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state.get('state') not in ('completed', 'failed', 'stopped') and state.get('pid'):
                try:
                    os.kill(int(state['pid']), 0)
                except ProcessLookupError:
                    pass
                else:
                    raise RuntimeError('Worker đang chạy cùng RUN_ID; đợi hoặc dừng trước khi chạy lại.')
        with (ROOT / 'worker.log').open('a', encoding='utf-8', buffering=1) as log:
            process = subprocess.Popen(
                [str(PYTHON), '-u', str(RUNTIME / 'runner.py'), '--config', str(config_path), '--mode', mode],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                start_new_session=True)
            last_progress = 0.
            try:
                for line in process.stdout:
                    log.write(line)
                    if 'CVFB_EVENT::' in line:
                        try:
                            ui.handle(json.loads(line.split('CVFB_EVENT::', 1)[1]))
                        except Exception as error:
                            print('Lỗi hiển thị event; worker vẫn chạy:', error, flush=True)
                        continue
                    progress = bool(re.search(r'\\d+/\\d+', line)) and ('it/s' in line or '%' in line)
                    if progress and time.monotonic() - last_progress < PROGRESS_SECONDS:
                        continue
                    if progress:
                        last_progress = time.monotonic()
                    print(line, end='', flush=True)
                returncode = process.wait()
            except KeyboardInterrupt:
                import signal
                os.killpg(process.pid, signal.SIGTERM)  # Dừng cả worker, torchrun và hai rank.
                process.wait()
                print('Đã ngắt worker. Checkpoint epoch hoàn tất gần nhất được giữ trong Output.')
                raise
        if returncode:
            raise RuntimeError(f'Worker lỗi (exit {returncode}); xem {ROOT}/worker.log và {run}/error.txt.')
        print('Xong bước:', mode)
    ''')
    markdown('explain-prepare', '''
    ## 9. Chuẩn bị dataset và xem ảnh/nhãn trước khi train

    **Mục đích:** kiểm tra GPU/CUDA NMS, game ID, ảnh thiếu; chuyển nhãn và xem dữ liệu thực tế.
    **Đầu ra:** bảng số ảnh/box, ảnh gốc cạnh GT, crop 4 vai trò và biểu đồ phân bố.
    Chưa tải pretrained hay train model. GT là nhãn sẵn có, **không phải kết quả model**.
    Kiểm tra box bao đúng người/bóng, tên lớp đúng và lớp hiếm có dữ liệu. Bóng nhỏ/cờ vàng
    là lý do cần xem crop và false positive ở bước test, không chỉ nhìn loss tổng.

    Nếu chạy từng cell, dừng tại đây để xem dữ liệu rồi mới chạy bước 10. Run All sẽ tiếp tục
    train tự động. Full worker kiểm tra lại dataset cached nên không phụ thuộc preview đã mở.
    ''')
    code('prepare', '''
    # Chỉ chuẩn bị dữ liệu và vẽ preview; không tiêu ngân sách main train 4 giờ.
    run_worker('prepare')
    prepared = json.loads((run / 'prepared_dataset.json').read_text())
    print('Data YAML:', prepared['data_yaml'])
    print(json.dumps(prepared['manifest']['counts'], ensure_ascii=False, indent=2))
    ''')
    markdown('explain-train', '''
    ## 10. Train và tự động test/render ngay sau đó

    **Đầu vào:** cấu hình đã lưu, dữ liệu đã kiểm tra. **Đầu ra:** best/last checkpoint,
    đường cong mỗi epoch, snapshot mỗi 10 epoch; sau train có báo cáo, CSV và ba video elip.
    Đây là cell chạy lâu. Trong output, phân biệt **smoke** (kiểm tra kỹ thuật), **main train**
    (học mô hình) và **evaluation/render** (kiểm tra kết quả). Progress batch là tiến độ epoch;
    tổng số epoch phụ thuộc tốc độ GPU/early stop, không phải dự báo chắc chắn cho 4 giờ.

    Snapshot epoch 10 là best tìm được tới epoch 10, có thể best_epoch nhỏ hơn 10. Dừng trước
    epoch 10 vẫn xuất best_final. Loss giảm chưa đủ để kết luận tốt: cần mAP val, AP bóng/GK,
    rồi IDF1/IDSW và video. Test tự chạy trong cùng worker khi train kết thúc bình thường;
    dừng thủ công hoặc runtime bị ngắt có thể khiến test chưa hoàn tất.
    ''')
    code('train-and-auto-test', '''
    # Full worker độc lập với Codex: smoke → main train → đánh giá best.pt → render video.
    # Có checkpoint + cùng cấu hình/filesystem: chạy lại để tiếp tục, không đổi RUN_ID khi resume.
    run_worker('smoke' if SMOKE_ONLY else 'full')
    print('Video:', ROOT / 'videos')
    print('Bundle:', ROOT.parent / 'cvfootball_results.zip')
    ''')
    markdown('explain-curves', '''
    ## 11. Xem lại đường cong và chẩn đoán

    **Mục đích:** đọc lịch sử lưu trên đĩa, không train lại. Train/val loss cùng giảm và mAP
    tăng là tín hiệu tiến bộ; train loss giảm nhưng val xấu đi có thể là overfit. Cần xem AP
    từng lớp để tránh player đông che đi bóng/GK yếu. Chẩn đoán chững là gợi ý theo cửa sổ
    lịch sử; ít epoch sẽ ghi chưa đủ dữ liệu. Early stopping quyết định bằng mAP val, không
    dùng nhận xét heuristic của biểu đồ. Stop summary cho biết lý do thực tế kết thúc lượt train.
    ''')
    code('review-curves', '''
    from IPython.display import display, Image, Markdown, FileLink
    visual_folder = 'smoke_visuals' if SMOKE_ONLY else 'visuals'
    curve = run / visual_folder / 'convergence.png'
    if curve.exists():
        display(Image(filename=str(curve)))
    else:
        print('Chưa có đường cong main train; xem log bước 10.')
    for name in (visual_folder+'/convergence_diagnosis.json', 'stop_summary.json',
                 'smoke_summary.json' if SMOKE_ONLY else 'training_summary.json'):
        path = run / name
        if path.exists():
            print(name)
            print(path.read_text(encoding='utf-8'))
    ''')
    markdown('explain-evaluation', '''
    ## 12. Đọc báo cáo, metric và frame từ video thực tế

    **Đầu ra:** detection metrics, tracking metrics trong báo cáo, keyframe raw/GT/overlay.
    mAP đo phát hiện; IDF1 cao/IDSW thấp phản ánh danh tính ổn định hơn; độ đúng đội là metric
    riêng. Metric tracking hiện gồm player + goalkeeper; team accuracy chỉ cho player sân.
    Predicted ball là dự đoán khi mất bóng, không phải detection thành công.

    Video SNMOT-139/136/145 cần kiểm tra đoạn va chạm, camera lia và cờ vàng. Keyframe giúp
    đọc nhanh nhưng không thay thế xem cả đoạn. Game 8 là regression đã dùng trước; cần thêm
    trận chưa dùng để chọn tham số trước khi kết luận khả năng tổng quát hóa.
    ''')
    code('review-evaluation', '''
    import csv
    report = run / 'REPORT.md'
    if report.exists():
        display(Markdown(report.read_text(encoding='utf-8')))
    else:
        print('Smoke: kiểm tra kỹ thuật, không kết luận chất lượng.' if SMOKE_ONLY else 'Chưa có REPORT.md: kiểm tra bước test trong log.')
    evaluation_folder = run / ('smoke_evaluation' if SMOKE_ONLY else 'evaluation')
    metrics = evaluation_folder / 'detection_metrics.csv'
    if metrics.exists():
        # Dùng stdlib, tránh import pandas khác phiên bản trong kernel hiển thị.
        with metrics.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.reader(stream))
        print('Detection CSV:')
        for row in rows[:20]:
            print(' | '.join(row))
    for path in sorted(evaluation_folder.glob('*_video_keyframes.png')):
        print(path.name)
        display(Image(filename=str(path)))
    ''')
    markdown('explain-downloads', '''
    ## 13. Lấy model và video về máy

    **Mục đích:** liệt kê file thật đã tạo, không ép train lại. `snapshots/best_final.pt`
    dùng inference; JSON cùng snapshot ghi best_epoch. `train/weights/last.pt` để resume nếu
    optimizer còn. Bundle chứa checkpoint/báo cáo/CSV/video, không kèm toàn bộ dataset/venv.

    Video: `/kaggle/working/cvfootball_gpt/videos/`. Bundle: `/kaggle/working/cvfootball_results.zip`.
    Nếu link dưới không được frontend hỗ trợ, dùng panel **Output** để tìm file tương ứng.
    Lưu Version và kiểm tra Output đã được giữ trước khi reset runtime.
    ''')
    code('download-results', '''
    artifacts = sorted((run / 'snapshots').glob('*.pt'))
    if SMOKE_ONLY:
        artifacts += sorted(run.glob('smoke_batch*/weights/best.pt'))
    video_folder = ROOT / 'videos' / ('smoke_'+RUN_ID) if SMOKE_ONLY else ROOT / 'videos'
    artifacts += sorted(video_folder.glob('*.mp4'))
    artifacts += [ROOT.parent / ('cvfootball_smoke_results.zip' if SMOKE_ONLY else 'cvfootball_results.zip')]
    for path in artifacts:
        if path.is_file():
            print(f'{path} — {path.stat().st_size / 1024**2:.1f} MiB')
            display(FileLink(str(path)))  # Link tiện dụng; Output panel là cách tải dự phòng.
    if not any(path.is_file() for path in artifacts):
        print('Chưa có artifact hoàn tất. Xem log/status của lượt chạy.')
    ''')
    return cells
