from pathlib import Path
import json,zlib,base64
r=Path(__file__).resolve().parent
cells=[]
def add(text,md=False):
    c=dict(cell_type='markdown' if md else 'code',metadata={},source=text.splitlines(True),id='v8-'+str(len(cells)))
    if not md: c.update(outputs=[],execution_count=None)
    cells.append(c)
add("""# V8 • Sàng lọc trên dự đoán V7
Chọn CPU và **Run all**. Notebook chứa nhãn và CSV cục bộ của 7 clip SoccerNet, không cần Drive hay video. Chỉ dùng nội bộ theo quyền dữ liệu. Không huấn luyện model. 

Bốn clip game 9 dùng để so sánh cấu hình. Ba clip game 8 đã xem dùng để kiểm tra lại. Mỗi clip 750 frame. Điểm bóng dùng IoU ≥ 0,5 và giữ mọi nhãn trong mẫu số recall. IDF1 tính cho cầu thủ và thủ môn. Tỷ lệ đúng đội tính trên các box cầu thủ ghép được. Các tỷ lệ lấy trung bình theo clip. Số lỗi lấy tổng.""",True)
add('%pip -q install motmetrics==1.4.0')
add("""from pathlib import Path
import tempfile, base64, zlib, sys, subprocess, shutil
import pandas as pd
work=Path(tempfile.mkdtemp(prefix='football_v8_'))
def unpack(name, payload):
    target=work/name
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(zlib.decompress(base64.b64decode(payload)))
print(work)""")
for f in [r/'screen.py']+list((r.parents[1]/'src/cvfootball').joinpath(n) for n in ['__init__.py','pipeline.py','data.py']):
    rel=str(f.relative_to(r.parents[1])).replace(chr(92),'/') if f.parent!=r else f.name
    add(f"(work/{rel!r}).parent.mkdir(parents=True,exist_ok=True)\n(work/{rel!r}).write_text("+repr(f.read_text(encoding='utf-8-sig'))+",encoding='utf8')")
add('## Dữ liệu nén theo clip\nCác ô sau chỉ khôi phục bảng CSV vào thư mục tạm.',True)
for f in sorted((r/'cache').glob('*.csv')):
    payload=base64.b64encode(zlib.compress(f.read_bytes(),9)).decode()
    add("unpack('cache/"+f.name+"', (\n"+''.join(repr(payload[i:i+120])+'\n' for i in range(0,len(payload),120))+"))")
    cells[-1]['metadata']={'collapsed':True,'cellView':'form'}
    cells[-1]['source'].insert(0,'#@title '+f.name+'\n')
add("""## So sánh
**path0/3/6** chọn tối đa một bóng theo chuỗi, có thể bỏ trống, nội suy tối đa 0/3/6 frame. **observed** chỉ lấy bóng V7 quan sát được. **top1** chọn điểm cao nhất từ 0,15. **bridge4** nối khoảng trống tối đa 4 frame trong cùng ID. **vote90** bỏ phiếu đội có trọng số. Các nhánh chạy độc lập trên cùng đầu vào.""",True)
add("""subprocess.run([sys.executable,str(work/'screen.py')],check=True)
out=work/'results'
out.mkdir(exist_ok=True)
for name in ['summary.csv','coverage.csv','clips.csv']:
    shutil.copy2(work/name,out/name)
    display(pd.read_csv(out/name).round(4))
archive=shutil.make_archive(str(work/'v8_results'),'zip',out)
from google.colab import files
files.download(archive)""")
nb=dict(cells=cells,nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'}})
target=r.parents[1]/'notebooks/15_v8_screen_colab.ipynb'
target.write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
print(target.stat().st_size)
for c in json.loads(target.read_text(encoding='utf8'))['cells'][2:-1]:
    if c['cell_type']=='code':exec(''.join(c['source']))
for f in (r/'cache').glob('*.csv'): assert f.read_bytes()==(work/'cache'/f.name).read_bytes()
assert (work/'screen.py').read_bytes()==(r/'screen.py').read_bytes()
compile(''.join(cells[-1]['source']),'result','exec')
print('cache OK, code OK')
