from draw import *
import subprocess

if __name__=='__main__':
    source=Source()
    people=pd.read_csv(out/'players.csv')
    stats=pd.read_csv(out/'shape.csv')
    ff=root/'experiments/soccernet_checkpoint_eval/qa_run/bin/ffmpeg.exe'
    for s in clips:
        d=people[people['clip']==s]
        st=stats[stats['clip']==s]
        render=prepare(s,d,st)
        best=int(st.groupby('frame').n.min().idxmax())
        cv.imwrite(str(out/f'{s}.jpg'),render(source,best),[cv.IMWRITE_JPEG_QUALITY,94])
        if '--preview' in sys.argv: continue
        cmd=[str(ff),'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1440x864',
             '-r','25','-i','-','-an','-c:v','libx264','-threads','6','-preset','veryfast',
             '-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(out/f'{s}.mp4')]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for f in range(750):
                proc.stdin.write(render(source,f))
        assert proc.returncode==0
        print(s,flush=True)

