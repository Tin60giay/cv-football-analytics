import unittest
import numpy as np
import pandas as pd
from cvfootball.pipeline import BallTrajectory, greedy_hits, tracking_metrics
from cvfootball.pipeline import raw_split
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch


class Policies(unittest.TestCase):
    def test_raw_predictions_bound_list_size_and_keep_gt_for_missed_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);images=root/'images/val';images.mkdir(parents=True)
            output=root/'output';output.mkdir()
            for frame in range(1,10):(images/f'SNMOT-139_{frame:06d}.jpg').touch()
            calls=[]
            def predict(paths,**kwargs):
                self.assertLessEqual(len(paths),2,'The input list itself must be bounded, not just the batch argument')
                calls.extend(paths)
                for path in paths:
                    boxes=np.empty((0,6)) if path.endswith('000003.jpg') else np.array([[1,2,3,4,.8,0.]])
                    yield SimpleNamespace(path=path,boxes=SimpleNamespace(data=SimpleNamespace(
                        cpu=lambda boxes=boxes:SimpleNamespace(numpy=lambda:boxes))))
            annotations=pd.DataFrame({'frame':list(range(9))+[99],'cls':['player']*10})
            fake_data=SimpleNamespace(gt=lambda seq:annotations,close=lambda:None)
            config=dict(batch=2,imgsz=1280,candidate_conf=.05,nms_iou=.7,device=0,workspace=str(root))
            with patch('cvfootball.pipeline.SoccerData',return_value=fake_data):
                raw,gt=raw_split(SimpleNamespace(predict=predict,names={0:'player',1:'goalkeeper',2:'referee',3:'ball'}),root,'val',config,output)
            self.assertEqual(len(calls),9)
            self.assertEqual(len(set(calls)),9)
            self.assertEqual(len(raw),8)
            self.assertEqual(set(gt.frame),set(range(9)))
            self.assertNotIn(2,set(raw.frame))

    def test_ball_prediction_expires_and_is_not_observed(self):
        ball=BallTrajectory(max_gap=2)
        first=np.array([[10,10,20,20,.9,3]],float)
        self.assertEqual(ball.update(first,.2)[1],"observed")
        self.assertEqual(ball.update(np.empty((0,6)),.2)[1],"predicted")
        self.assertEqual(ball.update(np.empty((0,6)),.2)[1],"predicted")
        self.assertEqual(ball.update(np.empty((0,6)),.2)[1],"missing")

    def test_duplicate_detection_cannot_count_twice(self):
        p=pd.DataFrame([[0,0,10,10,.9],[0,0,10,10,.8]],columns=['x1','y1','x2','y2','conf'])
        g=pd.DataFrame([[0,0,10,10]],columns=['x1','y1','x2','y2'])
        self.assertEqual(greedy_hits(p,g).hit.sum(),1)

    def test_identity_swaps_reduce_idf1(self):
        gt=[];pred=[]
        for f in range(4):
            for gid,x,team in [(1,0,'left'),(2,30,'right')]:
                gt.append(dict(frame=f,gt_id=gid,x=x,y=0,w=10,h=20,x1=x,y1=0,x2=x+10,y2=20,cls='player',team=team))
                pred.append(dict(frame=f,track_id=gid if f<2 else 3-gid,x1=x,y1=0,x2=x+10,y2=20,cls='player',team=0 if gid==1 else 1))
        swapped=tracking_metrics(pd.DataFrame(pred),pd.DataFrame(gt),4)
        self.assertEqual(swapped['num_switches'],2)
        self.assertLess(swapped['idf1'],1.)


if __name__=='__main__':unittest.main()
