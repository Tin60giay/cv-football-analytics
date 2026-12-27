from summary import *
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
def dashboard(x,a,chosen,filename='index.html'):
    template=Path('experiments/ablation7/dashboard.template.html').read_text(encoding='utf-8-sig')
    payload=dict(data=json.loads(x.to_json(orient='records')),summary=json.loads(a.to_json(orient='records')),winners=chosen,names=names,methods=methods)
    (root/filename).write_text(template.replace('__DATA__',json.dumps(payload,ensure_ascii=False,allow_nan=False)),encoding='utf8')
def pct(x):return f'{x*100:.2f}%'.replace('.',',')
def pp(x):return f'{x*100:+.2f}'.replace('.',',')
def reports(x,a,chosen):
    def row(k,g,c):
        return a[(a.model==k)&(a.game==g)&(a.code==c)].iloc[0]
    lines=[]
    def put(*items):lines.extend(items)
    def table(title):
        put('', '| '+' | '.join(title)+' |','|'+'|'.join(['---']*len(title))+'|')
    def entry(*items):put('| '+' | '.join(str(i) for i in items)+' |')
    put('# Ablation Study · Theo dõi cầu thủ trên SoccerNet','',
        'Báo cáo nội bộ CV Football. Ba detector dùng cùng 7 clip, 750 khung hình mỗi clip, 25 hình/giây. Có 5.250 khung hình nguồn, 15.750 lượt suy luận detector và 504 kết quả theo clip. 24 cấu hình xử lý dùng chung các dự đoán của từng detector. P2 và quỹ đạo bóng nằm ngoài thí nghiệm này.',
        '', '## Lựa chọn trên game 9 và kiểm tra trên game 8','',
        'Chọn một cấu hình cho mỗi detector bằng IDF1 trung bình của 4 clip game 9. Nếu bằng điểm, xét độ đúng đội, số lần đổi ID, MOTA rồi số bước. Chỉ đối chiếu trên 3 clip game 8 sau khi khóa lựa chọn. Mỗi game có ít clip và đã được dùng trong phát triển. Kết quả không phải điểm thi SoccerNet hay bằng chứng tổng quát cho trận mới.')
    table(['Detector','Chọn','IDF1 G9','IDF1 G8','Δ G8 so A (điểm %)','MOTA G8','Đổi ID G8','Đúng đội G8','Có đội G8'])
    for k in tags:
        c=chosen[k]['code'];v=row(k,9,c);t=row(k,8,c)
        entry(names[k],c,pct(v.idf1),pct(t.idf1),pp(t.idf1-row(k,8,'A').idf1),pct(t.mota),t.num_switches,pct(t.team_acc),pct(t.coverage))
    put('','![Đối chiếu IDF1](comparison.png)','', '## Giải thích mã cấu hình','')
    for m,t in methods.items():put(f'- **{m}** dùng {t}.')
    put('', 'Mỗi nhánh thử bốn tổ hợp. Không có hậu tố là gán đội theo màu áo với lịch sử ngắn. **+V** thêm tổng hợp màu áo theo track và bỏ phiếu offline. **+P** thêm bộ lọc màu cỏ HSV và đa giác bao mặt sân, đánh giá chân người theo đa số trong tối đa 5 quan sát gần nhau cùng ID. Hai bước có thể kết hợp. F+V+P tương ứng nhánh người của video FULL. ID chỉ nhất quán trong cùng clip và cùng phương án.',
        '', '## Chi tiết mốc A, video FULL và cấu hình chọn')
    table(['Game','Detector','Phương án','IDF1','MOTA','Đổi ID','Đứt đoạn','FP','FN','Đúng đội','Có đội'])
    for g in [9,8]:
        for k in tags:
            for c in dict.fromkeys(['A','F+V+P',chosen[k]['code']]):
                r=row(k,g,c)
                entry(g,names[k],c,pct(r.idf1),pct(r.mota),r.num_switches,r.num_fragmentations,r.num_false_positives,r.num_misses,pct(r.team_acc),pct(r.coverage))
    put('','## Tác động khi chỉ đổi một bước','',
        'Số dương ở cột IDF1 hoặc độ đúng đội là tăng theo điểm phần trăm. Số âm ở cột đổi ID là bớt lỗi. Cột thắng đếm số clip IDF1 tăng so với trước. +V chỉ đổi nhãn đội, không tác động ID. D → E bao gồm cả khôi phục sau che khuất dựa vào ngoại hình.')
    table(['Game','Detector','Trước → sau','Δ IDF1','Thắng','Δ đổi ID','Δ đúng đội','Δ MOTA'])
    def selected(k):return chosen[k]['code']
    for g in [9,8]:
        for k in tags:
            w=selected(k)[0]
            for b,c in [('A','B'),('B','C'),('D','E'),('E','F'),(w,w+'+V'),(w,w+'+P')]:
                r=row(k,g,c);s=row(k,g,b)
                mat=x[(x.model==k)&(x.game==g)].pivot(index='clip',columns='code',values='idf1')
                entry(g,names[k],b+' → '+c,pp(r.idf1-s.idf1),f'{(mat[c]>mat[b]).sum()}/{len(mat)}',int(r.num_switches-s.num_switches),pp(r.team_acc-s.team_acc),pp(r.mota-s.mota))
    put('','## Kiểm tra độ ổn định','',
        'Bỏ lần lượt một clip game 9 rồi chọn lại trên ba clip còn lại. Bảng cũng nêu hai lựa chọn phụ, đều xác định trên game 9.')
    table(['Detector','Chọn đủ 4','Bỏ 151','Bỏ 157','Bỏ 163','Bỏ 170','Ít đổi ID nhất','MOTA cao nhất'])
    for k in tags:
        r=chosen[k];entry(names[k],r['code'],*[r['omit_one_clip'][str(n)] for n in val],r['low_switch'],r['max_mota'])
    put('','## Kết quả từng clip của cấu hình đã chọn')
    table(['Game','Clip','Detector','Mã','IDF1','Δ so A','MOTA','Đổi ID','Đúng đội','Có đội'])
    for n in val+test:
        for k in tags:
            z=x[(x.model==k)&(x['clip']==n)].set_index('code')
            r=z.loc[selected(k)]
            entry(r.game,n,names[k],selected(k),pct(r.idf1),pp(r.idf1-z.loc['A'].idf1),pct(r.mota),r.num_switches,pct(r.team_acc),pct(r.coverage))
    put('','## Phương pháp và giới hạn','',
        '- Detector V7 best34, V8 YOLO26m epoch 20 và YOLO11m cũ. Ultralytics 8.4.174, PyTorch 2.6.0+cu124, RTX 4060 Laptop, FP16, batch 10, imgsz 1280, confidence 0,25, IoU NMS 0,70. Dự đoán và đặc trưng được tạo lại cho cả 7 clip. Mã SHA-256 của trọng số nằm trong models.json.',
        '- BoT-SORT dùng bù chuyển động sparse optical flow tính trước theo từng clip. Deep-EIoU dùng box quan sát cuối ghép lại với detection ở IoU ≥ 0,95. Bản D tắt cả ba hàm xử lý che khuất cần vector ngoại hình. E và F dùng ngưỡng IoU che khuất 0,5, tương đồng 0,7 và buffer tham số 24. Ngưỡng đã giữ cố định nên đây là cấu hình tốt nhất trong lưới đã thử.',
        '- OSNet x1.0 dùng trọng số SportsMOT. GTA-Link tách rồi nối track ở ngưỡng 0,4. Tính khoảng cách cosine trung bình qua tích vô hướng của hai trung bình vector đơn vị để tránh lặp lại mọi cặp. Không dùng nhãn thật ở bước theo dõi hay phân đội. GTA-Link, phân đội offline và bộ lọc sân dùng quan sát tương lai, chưa đo khả năng chạy trực tiếp.',
        '- Tracking chấm cầu thủ và thủ môn bằng motmetrics 1.4.0, ngưỡng IoU 0,5. Trọng tài không tham gia điểm tracking. Dùng nhãn vai trò từ detector từng khung cho cả hai tracker để kiểm soát biến. Video BoT-SORT cũ dùng nhãn vai trò theo đa số toàn track nên điểm A có thể khác đôi chút.',
        '- Gán đội ban đầu bằng phân cụm màu áo theo clip với seed 42, có lịch sử theo ID. Đúng đội đo trên box cầu thủ đã ghép theo IoU, chọn phép hoán đổi hai nhãn đội tốt hơn trong mỗi clip. Box không rõ đội tính vào mẫu số. Có đội là tỷ lệ được gán nhãn, không bảo đảm đúng. Điểm này không đánh giá nhận diện tên đội giữa hai trận.',
        '- Từng tỷ lệ là trung bình không trọng số giữa các clip. Số lần đổi ID, đứt đoạn, FP và FN là tổng. Không so trực tiếp tổng lỗi của game 9 với game 8 vì số clip khác nhau. Cả hai game đều từng được xem trước. Chỉ có hai trận độc lập, không dùng các frame liền nhau như các mẫu độc lập để kiểm định thống kê.',
        '', '## Tệp lưu kèm','',
        '- [Bảng tương tác](index.html) · [Dữ liệu 504 hàng](all_clips.csv) · [Tổng hợp](summary.csv) · [Chênh lệch theo cặp](paired_deltas.csv) · [Cấu hình khóa](selected.json).',
        '- CSV lưu tỷ lệ từ 0 đến 1, cột delta là sau trừ trước. Mỗi thư mục clip lưu các file track nén. Cột team là nhãn ban đầu, offline là nhãn đã bỏ phiếu, keep đánh dấu box qua lọc sân. Thư mục chosen_tracks chứa kết quả sau khi áp dụng cấu hình chọn.',
        '- Từ thư mục project_GPT chạy các file trong experiments/ablation7 theo thứ tự extract.py, gmc.py, study.py v7, study.py v8, study.py 11m, verify.py, report.py. Dùng bộ nhớ đệm đã lưu hoặc thư mục đầu ra mới cho lần thử khác. Thư viện GTA-Link và Deep-EIoU nằm trong experiments/v8_colab/qa. Không sử dụng trọng số detector QA.')
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
def tracks(chosen):
    target=root/'chosen_tracks';target.mkdir(exist_ok=True)
    for tag in tags:
        c=chosen[tag]['code']
        for n in val+test:
            p=pd.read_csv(root/str(n)/f'{tag}_{c[0]}.csv.gz')
            if '+P' in c:p=p[p.keep].copy()
            if '+V' in c:p['team']=p.offline
            p['team']=p.team.astype(int)
            p['config']=c
            assert not p.duplicated(['frame','track_id']).any()
            p[['frame','track_id','cls','team','conf','x1','y1','x2','y2','config']].to_csv(target/f'SNMOT-{n}_{tag}.csv.gz',index=False)
def plot(a,chosen):
    plt.rcParams.update({'font.family':'Segoe UI','font.size':12,'text.color':'#112e39','axes.labelcolor':'#112e39','xtick.color':'#486773','ytick.color':'#112e39'})
    fig,ax=plt.subplots(1,2,figsize=(13,5.2))
    fig.subplots_adjust(left=.134,right=.963,bottom=.15,top=.72,wspace=.42)
    fig.text(.03,.9,'Khả năng giữ đúng ID cầu thủ',weight='bold',fontsize=20)
    fig.text(.03,.825,'IDF1 trung bình mỗi clip (%)     •     Cao hơn là tốt hơn',fontsize=12)
    for j,(g,title) in enumerate([(9,'Game 9   /   Chọn trên 4 clip'),(8,'Game 8   /   Kiểm tra trên 3 clip')]):
        b=ax[j];b.set_title(title,loc='left',weight='bold',pad=12)
        for i,(label,col) in enumerate([('A · BoT-SORT','#889ca9'),('F+V+P · FULL','#d27336'),('Cấu hình chọn','#00816d')]):
            vs=[]
            for k in tags:
                code=['A','F+V+P',chosen[k]['code']][i]
                vs.append(a[(a.model==k)&(a.game==g)&(a.code==code)].iloc[0].idf1*100)
            bars=b.barh(np.arange(3)+(i-1)*.24,vs,.205,color=col,label=label)
            b.bar_label(bars,fmt='%.1f',padding=4,fontsize=10)
        b.set_yticks(range(3),[names[k] for k in tags],fontsize=10)
        b.set_xlim(0,104);b.invert_yaxis();b.set_axisbelow(True);b.grid(axis='x',color='#e0e8eb')
        b.spines[:].set_visible(False);b.tick_params(length=0)
    fig.legend(*ax[0].get_legend_handles_labels(),ncol=3,loc='lower center',frameon=False)
    fig.savefig(root/'comparison.png',dpi=155);plt.close(fig)
if __name__=='__main__':
    x,a,c=summarize()
    dashboard(x,a,c);reports(x,a,c);tracks(c);plot(a,c)
    with (root/'report.md').open('a',encoding='utf8') as f: f.write(chr(10)+Path('experiments/ablation7/findings.md').read_text(encoding='utf-8-sig'))
