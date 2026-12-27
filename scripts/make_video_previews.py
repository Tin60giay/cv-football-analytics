"""H.264 viewing copies and contact sheets from actual completed prediction videos."""
from pathlib import Path
import argparse
import json
import subprocess


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',required=True)
    parser.add_argument('--clips',nargs='+',default=['SNMOT-139','SNMOT-136','SNMOT-145'])
    args=parser.parse_args()
    import imageio_ffmpeg
    import cv2
    import numpy as np
    directory=Path(args.directory).resolve();records=[]
    for clip in args.clips:
        source=directory/f'{clip}_ellipse.mp4'
        if not (directory/f'{clip}_people.csv').exists():raise RuntimeError(f'{clip} is not finalized')
        target=directory/f'{clip}_preview.mp4';staged=directory/f'{clip}_preview.part.mp4'
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y',
            '-i',str(source),'-c:v','libx264','-preset','veryfast','-crf','22','-threads','4',
            '-pix_fmt','yuv420p','-an','-movflags','+faststart',str(staged)],check=True)
        cap=cv2.VideoCapture(str(staged))
        if not cap.isOpened():raise RuntimeError(f'Cannot decode {staged}')
        try:
            count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
            tiles=[]
            indices=[0,125,254,375,500,min(651,count-1)]
            for frame in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,image=cap.read()
                if not ok:raise RuntimeError(f'{clip}: failed to decode frame {frame}')
                tile=np.zeros((400,640,3),np.uint8);tile[40:]=cv2.resize(image,(640,360))
                cv2.putText(tile,f'{clip} | frame {frame} | {frame/fps:.2f}s',(12,27),
                            cv2.FONT_HERSHEY_SIMPLEX,.63,(255,255,255),1,cv2.LINE_AA)
                tiles.append(tile)
            cap.set(cv2.CAP_PROP_POS_FRAMES,count-1)
            if not cap.read()[0]:raise RuntimeError('Final frame is not decodable')
            if count!=750:raise RuntimeError(f'Expected 750 frames, got {count}')
            montage=np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:])])
            cv2.imwrite(str(directory/f'{clip}_contact_sheet.jpg'),montage,[cv2.IMWRITE_JPEG_QUALITY,92])
        finally:cap.release()
        staged.replace(target)
        record=dict(clip=clip,path=str(target),frames=count,fps=fps,seconds=count/fps,codec='H.264',bytes=target.stat().st_size)
        records.append(record);print(json.dumps(record),flush=True)
    info=directory/'viewing_copies.json'
    old=json.loads(info.read_text()) if info.exists() else []
    old=[r for r in old if r['clip'] not in args.clips]
    info.write_text(json.dumps(old+records,indent=2),encoding='utf-8')


if __name__=='__main__':main()
